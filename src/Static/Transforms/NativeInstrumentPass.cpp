/*
 * RustMC / GenMC -- Native Execution Instrumentation Pass.
 */

#include "NativeInstrumentPass.hpp"
#include "../../Error.hpp"
#include "../../EventAttr.hpp"
#include "../../MemAccess.hpp"

#include <llvm/Demangle/Demangle.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DataLayout.h>
#include <llvm/IR/DebugInfoMetadata.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/GlobalVariable.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/InstIterator.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/PassManager.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Passes/PassBuilder.h>
#include <llvm/Support/raw_ostream.h>
#include <llvm/Transforms/Scalar/SROA.h>
#include <llvm/Transforms/Utils/Cloning.h>
#include <llvm/Transforms/Utils/Mem2Reg.h>

#include <algorithm>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace llvm;

namespace {

static uint64_t alignUp(uint64_t val, uint64_t align)
{
	if (align <= 1)
		return val;
	return (val + align - 1) & ~(align - 1);
}

static int getATypeCode(Type *ty)
{
	if (ty->isPointerTy())
		return static_cast<int>(AType::Pointer);
	if (ty->isIntegerTy())
		return static_cast<int>(AType::Unsigned);
	return static_cast<int>(AType::Unsigned);
}

static std::string getFilenameFromDILoc(const DebugLoc &DL)
{
	if (!DL)
		return {};
	auto *scope = dyn_cast_or_null<DIScope>(DL.getScope());
	if (!scope)
		return {};
	auto *file = scope->getFile();
	if (!file)
		return {};
	auto fname = file->getFilename();
	auto dir = file->getDirectory();
	if (fname.empty())
		return {};
	if (fname.front() == '/' || dir.empty())
		return fname.str();
	std::string res = dir.str();
	if (res.back() != '/')
		res += '/';
	res += fname.str();
	return res;
}

static std::string demangleClean(StringRef rawRef)
{
	std::string raw = rawRef.str();
	auto dot = raw.rfind('.');
	if (dot != std::string::npos && dot + 1 < raw.size() &&
	    std::all_of(raw.begin() + dot + 1, raw.end(),
			[](unsigned char c) { return std::isdigit(c); }))
		raw.resize(dot);
	return llvm::demangle(raw);
}

static bool isArcRefcountName(const std::string &dem)
{
	bool isArc = dem.starts_with("<alloc::rcs::arc::Arc<") ||
		     dem.starts_with("<alloc::sync::Arc<");
	return isArc && (dem.ends_with(" as core::ops::drop::Drop>::drop") ||
			 dem.ends_with(" as core::clone::Clone>::clone") ||
			 dem.ends_with(">::increment_strong_count") ||
			 dem.ends_with(">::increment_strong_count_in") ||
			 dem.ends_with(">::decrement_strong_count") ||
			 dem.ends_with(">::decrement_strong_count_in") ||
			 dem.ends_with(" as arc_swap::ref_cnt::RefCnt>::inc"));
}

static bool isArcRefcountInst(const AtomicRMWInst *RMW)
{
	auto op = RMW->getOperation();
	if (op != AtomicRMWInst::Add && op != AtomicRMWInst::Sub)
		return false;
	auto *ci = dyn_cast<ConstantInt>(RMW->getValOperand());
	if (!ci || ci->getZExtValue() != 1)
		return false;
	if (const Function *F = RMW->getFunction()) {
		if (isArcRefcountName(demangleClean(F->getName())))
			return true;
	}
	/* Also inspect inlined debug scopes (under -O3, Arc::clone/drop are often inlined). */
	for (const DILocation *loc = RMW->getDebugLoc().get(); loc; loc = loc->getInlinedAt()) {
		if (auto *scope = loc->getScope()) {
			if (auto *sp = scope->getSubprogram()) {
				StringRef sym = sp->getLinkageName();
				if (sym.empty())
					sym = sp->getName();
				if (!sym.empty() && isArcRefcountName(demangleClean(sym)))
					return true;
			}
		}
	}
	return false;
}

class NativeInstrumenter {
public:
	NativeInstrumenter(Module &M, const std::vector<std::string> &entryFunNames,
			   bool forDetHV, const std::vector<std::string> &noopThreads)
		: M(M), Ctx(M.getContext()), DL(M.getDataLayout()), entryFunNames(entryFunNames),
		  forDetHV(forDetHV), noopThreads(noopThreads)
	{
		meta.locTable.push_back({0, ""}); /* locId 0 = unknown */
		declareRuntimeFunctions();
	}

	NativeInstrumentMeta run()
	{
		/* 0. In DetHV guest ELF mode, rename any defined user `main` so the
		 *    DetHVGuestRuntime C stub can own the real ELF entrypoint `main`. */
		if (forDetHV) {
			if (auto *mainF = M.getFunction("main")) {
				if (!mainF->isDeclaration()) {
					mainF->setName("__genmc_user_main");
					mainF->setLinkage(GlobalValue::InternalLinkage);
					renamedMain = true;
				}
			}
		}

		/* 1. Name all unnamed globals so every global has a unique symbol/name,
		 *    and ensure mutable globals are at least 8-byte aligned to match
		 *    GenMC's 8-byte word coherence buckets (SAddr::align()). */
		unsigned anonIdx = 0;
		for (auto &GV : M.globals()) {
			if (!GV.hasName())
				GV.setName("__genmc_anon_gv_" + std::to_string(anonIdx++));
			if (!GV.isDeclaration() && !GV.isConstant() && !GV.isThreadLocal() &&
			    !GV.hasAppendingLinkage() && GV.getAlign().valueOrOne().value() < 8) {
				GV.setAlignment(Align(8));
			}
		}

		/* 2. Lower thread_local globals to per-fiber TLS buffer offsets. */
		lowerTLSGlobals();

		/* 3. Intercept Rust panic / abort entrypoints. */
		interceptPanicsAndAborts();

		/* 3b. Short-circuit JoinInner<()>::join for --noop-threads sentinel TIDs
		 *     so inlined Drop::drop impls (e.g. BgThreads/ReadOnlyAccountsCache)
		 *     succeed with Ok(()) instead of panicking on Packet::Arc::is_unique. */
		guardNoopThreadJoins();

		/* 4. Inline small pure (non-atomic, non-spawning) leaf helpers and
		 *    promote local aggregates to registers before instrumentation. */
		inlinePureHelpersAndPromote();

		/* 5. Compute sound interprocedural NoThreadEscape info for alloca args. */
		computeNoThreadEscapeInfo();

		/* Detect whether the module emits LLVM !noundef metadata on definite
		 * scalar loads (as rustc does). In Rust under -O3, SROA/InstCombine
		 * expand enum/struct memcpys into plain scalar/vector loads WITHOUT
		 * !noundef (which legally read uninitialized padding/inactive variant
		 * bytes); honoring !noundef distinguishes those from real UB reads
		 * while keeping strict uninit checking for C modules. */
		moduleUsesNoundefLoads = false;
		for (const auto &F : M) {
			if (F.isDeclaration())
				continue;
			for (const auto &I : instructions(F)) {
				if (auto *LI = dyn_cast<LoadInst>(&I)) {
					if (LI->hasMetadata(LLVMContext::MD_noundef)) {
						moduleUsesNoundefLoads = true;
						break;
					}
				}
			}
			if (moduleUsesNoundefLoads)
				break;
		}

		/* 6. Collect all defined functions to instrument (before adding wrappers). */
		std::vector<Function *> funcsToInstrument;
		for (auto &F : M) {
			if (F.isDeclaration())
				continue;
			auto name = F.getName();
			if (name.starts_with("__genmc_") && name != "__genmc_user_main")
				continue;
			funcsToInstrument.push_back(&F);
		}

		/* 7. Strip memory/nosync attributes that become invalid once
		 *    instrumentation calls are inserted into functions. */
		stripConflictingAttributes();

		/* 8. Instrument every defined function. */
		for (auto *F : funcsToInstrument) {
			if (F->isDeclaration())
				continue;
			instrumentFunction(*F);
		}

		/* 9. Build entry wrapper (@__genmc_entry_wrapper) and handle global_ctors. */
		createEntryWrapper();

		/* 10. Emit @__genmc_global_table / @__genmc_func_table for ORC JIT. */
		emitDescriptorTables();

		/* Verify transformed module IR before handing to ORC JIT. */
		std::string verifyErr;
		raw_string_ostream verifyOS(verifyErr);
		if (verifyModule(M, &verifyOS)) {
			ERROR("NativeInstrumentPass produced invalid LLVM IR:\n" + verifyErr + "\n");
		}

		return std::move(meta);
	}

private:
	Module &M;
	LLVMContext &Ctx;
	const DataLayout &DL;
	std::vector<std::string> entryFunNames;
	bool forDetHV = false;
	bool renamedMain = false;
	std::vector<std::string> noopThreads;
	NativeInstrumentMeta meta;

	/* Whether input IR attaches !noundef to definite loads (rustc) */
	bool moduleUsesNoundefLoads = false;

	/* Debug location deduplication */
	std::unordered_map<std::string, uint32_t> locMap;

	/* TLS globals lowered to non-TLS init templates: GV -> tlsOffset */
	std::unordered_map<GlobalVariable *, uint64_t> tlsInitOffsets;

	/* Interprocedural NoThreadEscape analysis results */
	std::unordered_set<const Function *> maySpawnFns;
	std::unordered_map<const Function *, std::vector<bool>> paramEscapes;

	/* Declared runtime hooks */
	FunctionCallee fnLoad;
	FunctionCallee fnLoadBytes;
	FunctionCallee fnStore;
	FunctionCallee fnStoreBytes;
	FunctionCallee fnCmpXchg;
	FunctionCallee fnAtomicRMW;
	FunctionCallee fnAtomicRMWAttr;
	FunctionCallee fnFence;
	FunctionCallee fnMemcpy;
	FunctionCallee fnMemmove;
	FunctionCallee fnMemset;
	FunctionCallee fnBcmp;
	FunctionCallee fnMemchr;
	FunctionCallee fnMemrchr;
	FunctionCallee fnStrcmp;
	FunctionCallee fnStrncmp;
	FunctionCallee fnRealloc;
	FunctionCallee fnFrameEnter;
	FunctionCallee fnFrameExit;
	FunctionCallee fnAlloca;
	FunctionCallee fnTlsAddr;
	FunctionCallee fnRustPanic;
	FunctionCallee fnAbort;
	FunctionCallee fnNoopThreadEnter;
	FunctionCallee fnNoopThreadExit;

	bool matchesNoopThreads(const std::string &dem) const
	{
		for (const auto &pat : noopThreads) {
			if (!pat.empty() && dem.find(pat) != std::string::npos)
				return true;
		}
		return false;
	}

	bool callInlinedInNoopThread(const CallInst *CI) const
	{
		if (noopThreads.empty())
			return false;
		for (const DILocation *loc = CI->getDebugLoc().get(); loc;
		     loc = loc->getInlinedAt()) {
			if (auto *scope = loc->getScope()) {
				if (auto *sp = scope->getSubprogram()) {
					StringRef sym = sp->getLinkageName();
					if (sym.empty())
						sym = sp->getName();
					if (!sym.empty() && matchesNoopThreads(demangleClean(sym)))
						return true;
				}
			}
		}
		return false;
	}

	void guardNoopThreadJoins()
	{
		if (forDetHV || noopThreads.empty())
			return;
		for (auto &F : M) {
			if (F.isDeclaration())
				continue;
			auto dem = demangleClean(F.getName());
			if (dem != "<std::thread::lifecycle::JoinInner<()>>::join" &&
			    dem != "<std::thread::join_handle::JoinHandle<()>>::join")
				continue;
			auto *stTy = dyn_cast<StructType>(F.getReturnType());
			if (!stTy || stTy->getNumElements() != 2 ||
			    !stTy->getElementType(0)->isPointerTy() ||
			    !stTy->getElementType(1)->isPointerTy())
				continue;

			CallInst *joinCall = nullptr;
			for (auto &I : instructions(F)) {
				if (auto *CI = dyn_cast<CallInst>(&I)) {
					if (auto *callee = CI->getCalledFunction()) {
						auto name = callee->getName();
						if ((name == "pthread_join" ||
						     name == "__VERIFIER_thread_join") &&
						    CI->arg_size() >= 1 &&
						    CI->getArgOperand(0)->getType()->isIntegerTy()) {
							joinCall = CI;
							break;
						}
					}
				}
			}
			if (!joinCall)
				continue;

			BasicBlock *origBB = joinCall->getParent();
			BasicBlock *realJoinBB = origBB->splitBasicBlock(joinCall, "real.join");
			BasicBlock *noopRetBB = BasicBlock::Create(Ctx, "noop.join.ret", &F);
			IRBuilder<> RetB(noopRetBB);
			RetB.CreateRet(Constant::getNullValue(stTy));

			origBB->getTerminator()->eraseFromParent();
			IRBuilder<> CmpB(origBB);
			Value *tidVal = joinCall->getArgOperand(0);
			Value *isNoop = CmpB.CreateICmpEQ(
				tidVal, ConstantInt::get(tidVal->getType(), 0x7FFF0000ULL));
			CmpB.CreateCondBr(isNoop, noopRetBB, realJoinBB);
		}
	}

	void declareRuntimeFunctions()
	{
		auto *voidTy = Type::getVoidTy(Ctx);
		auto *ptrTy = PointerType::getUnqual(Ctx);
		auto *i8Ty = Type::getInt8Ty(Ctx);
		auto *i32Ty = Type::getInt32Ty(Ctx);
		auto *i64Ty = Type::getInt64Ty(Ctx);

		fnLoad = M.getOrInsertFunction(
			"__genmc_rt_load",
			FunctionType::get(i64Ty, {ptrTy, i32Ty, i32Ty, i32Ty, i32Ty, i32Ty}, false));
		fnLoadBytes = M.getOrInsertFunction(
			"__genmc_rt_load_bytes",
			FunctionType::get(voidTy, {ptrTy, ptrTy, i64Ty, i32Ty, i32Ty, i32Ty},
					  false));
		fnStore = M.getOrInsertFunction(
			"__genmc_rt_store",
			FunctionType::get(voidTy, {ptrTy, i64Ty, i32Ty, i32Ty, i32Ty, i32Ty}, false));
		fnStoreBytes = M.getOrInsertFunction(
			"__genmc_rt_store_bytes",
			FunctionType::get(voidTy, {ptrTy, ptrTy, i64Ty, i32Ty, i32Ty}, false));
		fnCmpXchg = M.getOrInsertFunction(
			"__genmc_rt_cmpxchg",
			FunctionType::get(i64Ty,
					  {ptrTy, i64Ty, i64Ty, i32Ty, i32Ty, i32Ty, i32Ty, ptrTy, i32Ty},
					  false));
		fnAtomicRMW = M.getOrInsertFunction(
			"__genmc_rt_atomicrmw",
			FunctionType::get(i64Ty, {ptrTy, i64Ty, i32Ty, i32Ty, i32Ty, i32Ty, i32Ty},
					  false));
		if (!forDetHV) {
			fnAtomicRMWAttr = M.getOrInsertFunction(
				"__genmc_rt_atomicrmw_attr",
				FunctionType::get(
					i64Ty,
					{ptrTy, i64Ty, i32Ty, i32Ty, i32Ty, i32Ty, i32Ty, i32Ty},
					false));
			fnNoopThreadEnter = M.getOrInsertFunction(
				"__genmc_rt_noop_thread_enter", FunctionType::get(voidTy, {}, false));
			fnNoopThreadExit = M.getOrInsertFunction(
				"__genmc_rt_noop_thread_exit", FunctionType::get(voidTy, {}, false));
		}
		fnFence = M.getOrInsertFunction(
			"__genmc_rt_fence",
			FunctionType::get(voidTy, {i32Ty, i32Ty}, false));
		fnMemcpy = M.getOrInsertFunction(
			"__genmc_rt_memcpy",
			FunctionType::get(ptrTy, {ptrTy, ptrTy, i64Ty, i32Ty}, false));
		fnMemmove = M.getOrInsertFunction(
			"__genmc_rt_memmove",
			FunctionType::get(ptrTy, {ptrTy, ptrTy, i64Ty, i32Ty}, false));
		fnMemset = M.getOrInsertFunction(
			"__genmc_rt_memset",
			FunctionType::get(ptrTy, {ptrTy, i8Ty, i64Ty, i32Ty}, false));
		if (forDetHV) {
			fnBcmp = M.getOrInsertFunction(
				"__genmc_rt_bcmp",
				FunctionType::get(i32Ty, {ptrTy, ptrTy, i64Ty}, false));
			fnMemchr = M.getOrInsertFunction(
				"__genmc_rt_memchr",
				FunctionType::get(ptrTy, {ptrTy, i32Ty, i64Ty}, false));
			fnMemrchr = M.getOrInsertFunction(
				"__genmc_rt_memrchr",
				FunctionType::get(ptrTy, {ptrTy, i32Ty, i64Ty}, false));
			fnStrcmp = M.getOrInsertFunction(
				"__genmc_rt_strcmp",
				FunctionType::get(i32Ty, {ptrTy, ptrTy}, false));
			fnStrncmp = M.getOrInsertFunction(
				"__genmc_rt_strncmp",
				FunctionType::get(i32Ty, {ptrTy, ptrTy, i64Ty}, false));
			fnRealloc = M.getOrInsertFunction(
				"__genmc_rt_realloc",
				FunctionType::get(ptrTy, {ptrTy, i64Ty}, false));
		}
		fnFrameEnter = M.getOrInsertFunction(
			"__genmc_rt_frame_enter",
			FunctionType::get(i64Ty, {}, false));
		fnFrameExit = M.getOrInsertFunction(
			"__genmc_rt_frame_exit",
			FunctionType::get(voidTy, {i64Ty}, false));
		fnAlloca = M.getOrInsertFunction(
			"__genmc_rt_alloca",
			FunctionType::get(ptrTy, {i64Ty, i64Ty, i32Ty}, false));
		fnTlsAddr = M.getOrInsertFunction(
			"__genmc_rt_tls_addr",
			FunctionType::get(ptrTy, {i64Ty}, false));
		fnRustPanic = M.getOrInsertFunction(
			"__genmc_rt_rust_panic",
			FunctionType::get(voidTy, {}, false));
		fnAbort = M.getOrInsertFunction(
			"__genmc_rt_abort",
			FunctionType::get(voidTy, {}, false));
	}

	uint32_t getLocId(const Instruction *I)
	{
		if (!I || !I->getDebugLoc())
			return 0;
		const auto &dbg = I->getDebugLoc();
		int line = static_cast<int>(dbg.getLine());
		if (line <= 0)
			return 0;
		std::string file = getFilenameFromDILoc(dbg);
		std::string key = file + ":" + std::to_string(line);
		auto it = locMap.find(key);
		if (it != locMap.end())
			return it->second;
		uint32_t id = static_cast<uint32_t>(meta.locTable.size());
		meta.locTable.emplace_back(line, std::move(file));
		locMap.emplace(std::move(key), id);
		return id;
	}

	/* Recursively expand any ConstantExpr users of V inside instructions so V
	 * can be replaced by a runtime call value. */
	static void expandConstantExprUsers(Constant *C)
	{
		bool changed = true;
		while (changed) {
			changed = false;
			std::vector<ConstantExpr *> ceUsers;
			for (User *U : C->users()) {
				if (auto *CE = dyn_cast<ConstantExpr>(U))
					ceUsers.push_back(CE);
			}
			for (ConstantExpr *CE : ceUsers) {
				expandConstantExprUsers(CE);
				std::vector<Instruction *> instUsers;
				for (User *U : CE->users()) {
					if (auto *I = dyn_cast<Instruction>(U))
						instUsers.push_back(I);
				}
				for (Instruction *I : instUsers) {
					Instruction *mat = CE->getAsInstruction();
					if (auto *phi = dyn_cast<PHINode>(I)) {
						/* Materialize per incoming edge */
						bool first = true;
						for (unsigned k = 0; k < phi->getNumIncomingValues(); ++k) {
							if (phi->getIncomingValue(k) != CE)
								continue;
							Instruction *edgeMat =
								first ? mat : CE->getAsInstruction();
							first = false;
							auto *predBB = phi->getIncomingBlock(k);
							edgeMat->insertBefore(
								predBB->getTerminator()->getIterator());
							phi->setIncomingValue(k, edgeMat);
						}
						if (first)
							mat->deleteValue();
					} else {
						mat->insertBefore(I->getIterator());
						I->replaceUsesOfWith(CE, mat);
					}
					changed = true;
				}
				if (CE->use_empty())
					CE->destroyConstant();
			}
		}
	}

	void lowerTLSGlobals()
	{
		std::vector<GlobalVariable *> tlsVars;
		for (auto &GV : M.globals()) {
			if (GV.isThreadLocal() && !GV.isDeclaration())
				tlsVars.push_back(&GV);
		}
		if (tlsVars.empty())
			return;

		uint64_t curOffset = 0;
		auto *i64Ty = Type::getInt64Ty(Ctx);

		for (GlobalVariable *GV : tlsVars) {
			uint64_t size = DL.getTypeAllocSize(GV->getValueType());
			uint64_t align = GV->getAlign().valueOrOne().value();
			if (align < 8)
				align = 8;
			curOffset = alignUp(curOffset, align);
			uint64_t myOffset = curOffset;
			curOffset += std::max<uint64_t>(size, 1);

			expandConstantExprUsers(GV);

			/* Collect instruction uses of GV */
			std::vector<Use *> instUses;
			for (Use &U : GV->uses()) {
				if (isa<Instruction>(U.getUser()))
					instUses.push_back(&U);
			}

			std::vector<Instruction *> toErase;
			for (Use *U : instUses) {
				auto *I = cast<Instruction>(U->getUser());
				if (auto *II = dyn_cast<IntrinsicInst>(I)) {
					if (II->getIntrinsicID() == Intrinsic::threadlocal_address) {
						IRBuilder<> B(II);
						Value *addr = B.CreateCall(
							fnTlsAddr, {ConstantInt::get(i64Ty, myOffset)});
						II->replaceAllUsesWith(addr);
						toErase.push_back(II);
						continue;
					}
				}
				if (auto *phi = dyn_cast<PHINode>(I)) {
					unsigned idx = phi->getIncomingValueNumForOperand(U->getOperandNo());
					BasicBlock *predBB = phi->getIncomingBlock(idx);
					IRBuilder<> B(predBB->getTerminator());
					Value *addr = B.CreateCall(
						fnTlsAddr, {ConstantInt::get(i64Ty, myOffset)});
					U->set(addr);
				} else {
					IRBuilder<> B(I);
					Value *addr = B.CreateCall(
						fnTlsAddr, {ConstantInt::get(i64Ty, myOffset)});
					U->set(addr);
				}
			}
			for (Instruction *dead : toErase)
				dead->eraseFromParent();

			/* Convert GV into a regular non-TLS internal global so ORC JIT
			 * emits and relocates its initializer; we copy it into tlsInitTemplate. */
			GV->setThreadLocal(false);
			GV->setThreadLocalMode(GlobalValue::NotThreadLocal);
			GV->setLinkage(GlobalValue::InternalLinkage);
			tlsInitOffsets[GV] = myOffset;
		}

		meta.tlsBlockSize = alignUp(curOffset, 64);
	}

	static std::string stripCloneSuffix(std::string s)
	{
		auto dot = s.rfind('.');
		if (dot != std::string::npos && dot + 1 < s.size()) {
			bool allDigits = true;
			for (size_t i = dot + 1; i < s.size(); ++i) {
				if (!std::isdigit(static_cast<unsigned char>(s[i]))) {
					allDigits = false;
					break;
				}
			}
			if (allDigits)
				s.resize(dot);
		}
		return s;
	}

	void interceptPanicsAndAborts()
	{
		for (auto &F : M) {
			auto rawName = F.getName().str();
			auto dem = stripCloneSuffix(llvm::demangle(rawName));
			bool isRustPanic =
				(rawName == "rust_begin_unwind" ||
				 rawName.starts_with("rust_begin_unwind.") ||
				 rawName == "__rust_start_panic" ||
				 rawName.starts_with("__rust_start_panic.") ||
				 dem == "rust_begin_unwind" ||
				 dem.ends_with("::rust_begin_unwind") ||
				 dem == "__rust_start_panic" ||
				 dem.ends_with("::__rust_start_panic") ||
				 dem == "std::panicking::panic_with_hook");
			bool isAbort = (rawName == "abort");
			if (!isRustPanic && !isAbort)
				continue;

			if (!F.isDeclaration())
				F.deleteBody();
			F.setLinkage(GlobalValue::InternalLinkage);
			auto *BB = BasicBlock::Create(Ctx, "entry", &F);
			IRBuilder<> B(BB);
			B.CreateCall(isRustPanic ? fnRustPanic : fnAbort);
			B.CreateUnreachable();
		}
	}

	static bool isKnownNonSpawningDecl(StringRef name)
	{
		return name.starts_with("llvm.") || name.starts_with("__genmc_rt_") ||
		       name == "__VERIFIER_malloc" || name == "__VERIFIER_malloc_aligned" ||
		       name == "__VERIFIER_free" || name == "__rust_alloc" ||
		       name == "__rust_alloc_zeroed" || name == "__rust_dealloc" ||
		       name == "memcpy" || name == "memmove" || name == "memset" ||
		       name == "memcmp" || name == "bcmp" || name == "strlen";
	}

	static bool isPureLocalHelper(const Function &F)
	{
		if (F.isDeclaration() || F.isVarArg() || F.getName().starts_with("__genmc_"))
			return false;
		unsigned instCount = 0;
		for (const auto &BB : F) {
			for (const auto &I : BB) {
				if (++instCount > 80)
					return false;
				if (isa<AtomicCmpXchgInst>(&I) || isa<AtomicRMWInst>(&I) ||
				    isa<FenceInst>(&I))
					return false;
				if (auto *LI = dyn_cast<LoadInst>(&I))
					if (LI->isAtomic() || LI->isVolatile())
						return false;
				if (auto *SI = dyn_cast<StoreInst>(&I))
					if (SI->isAtomic() || SI->isVolatile())
						return false;
				if (auto *CB = dyn_cast<CallBase>(&I)) {
					auto *callee = CB->getCalledFunction();
					if (!callee)
						return false;
					auto name = callee->getName();
					if (!callee->isIntrinsic() &&
					    name.starts_with("__VERIFIER_"))
						return false;
					if (name == "pthread_create" || name == "pthread_join" ||
					    name == "syscall" || name.starts_with("__genmc_"))
						return false;
				}
			}
		}
		return true;
	}

	/* Inline small pure non-atomic helpers (e.g. Range::next, wrapping arithmetic)
	 * and run SROA+Mem2Reg on pure functions so local loop state stays in CPU registers. */
	void inlinePureHelpersAndPromote()
	{
		for (int round = 0; round < 3; ++round) {
			std::vector<CallInst *> toInline;
			for (auto &F : M) {
				if (F.isDeclaration() || F.getName().starts_with("__genmc_"))
					continue;
				for (auto &I : instructions(F)) {
					auto *CI = dyn_cast<CallInst>(&I);
					if (!CI)
						continue;
					auto *callee = CI->getCalledFunction();
					if (!callee || callee == &F)
						continue;
					if (isPureLocalHelper(*callee))
						toInline.push_back(CI);
				}
			}
			if (toInline.empty())
				break;
			bool anyInlined = false;
			for (CallInst *CI : toInline) {
				InlineFunctionInfo ifi;
				if (InlineFunction(*CI, ifi).isSuccess())
					anyInlined = true;
			}
			if (!anyInlined)
				break;
		}

		/* Run SROA + Mem2Reg ONLY on functions that have no atomics, no spawns,
		 * and no __VERIFIER_* calls (so pure compute functions like hash loops keep
		 * local structs/iterators in registers without ever touching shared provenance). */
		FunctionAnalysisManager fam;
		LoopAnalysisManager lam;
		CGSCCAnalysisManager cgam;
		ModuleAnalysisManager mam;
		PassBuilder pb;
		pb.registerModuleAnalyses(mam);
		pb.registerCGSCCAnalyses(cgam);
		pb.registerFunctionAnalyses(fam);
		pb.registerLoopAnalyses(lam);
		pb.crossRegisterProxies(lam, fam, cgam, mam);

		FunctionPassManager fpm;
		fpm.addPass(SROAPass(SROAOptions::ModifyCFG));
		fpm.addPass(PromotePass());

		for (auto &F : M) {
			if (F.isDeclaration() || F.getName().starts_with("__genmc_"))
				continue;
			bool hasSyncOrAlloc = false;
			for (const auto &I : instructions(F)) {
				if (isa<AtomicCmpXchgInst>(&I) || isa<AtomicRMWInst>(&I) ||
				    isa<FenceInst>(&I)) {
					hasSyncOrAlloc = true;
					break;
				}
				if (auto *LI = dyn_cast<LoadInst>(&I)) {
					if (LI->isAtomic()) {
						hasSyncOrAlloc = true;
						break;
					}
				} else if (auto *SI = dyn_cast<StoreInst>(&I)) {
					if (SI->isAtomic()) {
						hasSyncOrAlloc = true;
						break;
					}
				} else if (auto *CB = dyn_cast<CallBase>(&I)) {
					auto *callee = CB->getCalledFunction();
					if (!callee || (!callee->isIntrinsic() &&
							!isPureLocalHelper(*callee))) {
						hasSyncOrAlloc = true;
						break;
					}
				}
			}
			if (!hasSyncOrAlloc)
				fpm.run(F, fam);
		}
	}

	/* Compute sound interprocedural maySpawn and paramEscapes sets. */
	void computeNoThreadEscapeInfo()
	{
		maySpawnFns.clear();
		paramEscapes.clear();

		/* Step 1: Fixed-point computation of functions that may spawn a thread
		 * or call an unknown/indirect function. */
		for (const auto &F : M) {
			if (F.isDeclaration()) {
				if (!isKnownNonSpawningDecl(F.getName()))
					maySpawnFns.insert(&F);
				continue;
			}
			for (const auto &I : instructions(F)) {
				if (auto *CB = dyn_cast<CallBase>(&I)) {
					auto *callee = CB->getCalledFunction();
					if (!callee || (callee->isDeclaration() &&
							!isKnownNonSpawningDecl(callee->getName()))) {
						maySpawnFns.insert(&F);
						break;
					}
				}
			}
		}

		bool changed = true;
		while (changed) {
			changed = false;
			for (const auto &F : M) {
				if (F.isDeclaration() || maySpawnFns.count(&F))
					continue;
				for (const auto &I : instructions(F)) {
					if (auto *CB = dyn_cast<CallBase>(&I)) {
						if (auto *callee = CB->getCalledFunction()) {
							if (maySpawnFns.count(callee)) {
								maySpawnFns.insert(&F);
								changed = true;
								break;
							}
						}
					}
				}
			}
		}

		/* Step 2: Fixed-point computation of per-parameter escape status. */
		for (const auto &F : M) {
			bool defaultEsc = F.isDeclaration() || maySpawnFns.count(&F);
			paramEscapes[&F].assign(F.arg_size(), defaultEsc);
		}

		auto checkValueEscapes = [&](const Value *root) -> bool {
			std::vector<const Value *> work = {root};
			std::unordered_set<const Value *> visited;
			while (!work.empty()) {
				const Value *V = work.back();
				work.pop_back();
				if (!visited.insert(V).second)
					continue;
				for (const Use &U : V->uses()) {
					const User *usr = U.getUser();
					if (auto *GEP = dyn_cast<GetElementPtrInst>(usr)) {
						work.push_back(GEP);
					} else if (auto *BC = dyn_cast<BitCastInst>(usr)) {
						work.push_back(BC);
					} else if (auto *ASC = dyn_cast<AddrSpaceCastInst>(usr)) {
						work.push_back(ASC);
					} else if (auto *FR = dyn_cast<FreezeInst>(usr)) {
						work.push_back(FR);
					} else if (auto *LI = dyn_cast<LoadInst>(usr)) {
						if (LI->isAtomic())
							return true;
					} else if (auto *SI = dyn_cast<StoreInst>(usr)) {
						if (SI->isAtomic() || U.getOperandNo() == 0)
							return true;
					} else if (auto *II = dyn_cast<IntrinsicInst>(usr)) {
						auto id = II->getIntrinsicID();
						if (id == Intrinsic::lifetime_start ||
						    id == Intrinsic::lifetime_end ||
						    id == Intrinsic::dbg_declare ||
						    id == Intrinsic::dbg_value ||
						    id == Intrinsic::dbg_assign)
							continue;
						if (isa<AnyMemSetInst>(II) && !II->isVolatile() &&
						    U.getOperandNo() == 0)
							continue;
						if ((isa<AnyMemCpyInst>(II) || isa<MemMoveInst>(II)) &&
						    !II->isVolatile() &&
						    (U.getOperandNo() == 0 || U.getOperandNo() == 1))
							continue;
						return true;
					} else if (auto *CB = dyn_cast<CallBase>(usr)) {
						if (CB->isCallee(&U))
							return true;
						auto *callee = CB->getCalledFunction();
						if (!callee || callee->isDeclaration())
							return true;
						unsigned argNo = CB->getArgOperandNo(&U);
						if (argNo >= callee->arg_size() ||
						    paramEscapes[callee][argNo])
							return true;
					} else {
						return true;
					}
				}
			}
			return false;
		};

		changed = true;
		while (changed) {
			changed = false;
			for (const auto &F : M) {
				if (F.isDeclaration() || maySpawnFns.count(&F))
					continue;
				auto &vec = paramEscapes[&F];
				for (unsigned k = 0; k < F.arg_size(); ++k) {
					if (vec[k])
						continue;
					const Argument *arg = F.getArg(k);
					if (!arg->getType()->isPointerTy())
						continue;
					if (checkValueEscapes(arg)) {
						vec[k] = true;
						changed = true;
					}
				}
			}
		}
	}

	void stripConflictingAttributes()
	{
		static const Attribute::AttrKind badAttrs[] = {
			Attribute::Memory,
			Attribute::NoSync,
			Attribute::WillReturn,
			Attribute::NoFree,
			Attribute::Speculatable,
			Attribute::NoCallback,
			Attribute::Convergent,
			Attribute::NoRecurse,
		};
		for (auto &F : M) {
			if (F.isIntrinsic())
				continue;
			for (auto kind : badAttrs)
				F.removeFnAttr(kind);
			for (auto &BB : F) {
				for (auto &I : BB) {
					if (auto *CB = dyn_cast<CallBase>(&I)) {
						for (auto kind : badAttrs)
							CB->removeFnAttr(kind);
					}
				}
			}
		}
	}

	/* Sound escape check for AllocaInst using interprocedural NoThreadEscape info.
	 * Returns true iff AI can never escape to another thread (never stored as a
	 * value, never returned, never converted to int, never used atomically, and
	 * only passed to non-spawning callees that do not capture the parameter). */
	bool isStrictlyNonEscapingAlloca(AllocaInst *AI) const
	{
		std::vector<const Value *> work = {AI};
		std::unordered_set<const Value *> visited;
		while (!work.empty()) {
			const Value *V = work.back();
			work.pop_back();
			if (!visited.insert(V).second)
				continue;

			for (const Use &U : V->uses()) {
				const User *usr = U.getUser();
				if (auto *GEP = dyn_cast<GetElementPtrInst>(usr)) {
					work.push_back(GEP);
				} else if (auto *BC = dyn_cast<BitCastInst>(usr)) {
					work.push_back(BC);
				} else if (auto *ASC = dyn_cast<AddrSpaceCastInst>(usr)) {
					work.push_back(ASC);
				} else if (auto *FR = dyn_cast<FreezeInst>(usr)) {
					work.push_back(FR);
				} else if (auto *LI = dyn_cast<LoadInst>(usr)) {
					if (LI->isAtomic())
						return false;
				} else if (auto *SI = dyn_cast<StoreInst>(usr)) {
					if (SI->isAtomic())
						return false;
					/* Pointer being stored as a VALUE escapes! */
					if (U.getOperandNo() == 0)
						return false;
				} else if (auto *II = dyn_cast<IntrinsicInst>(usr)) {
					auto id = II->getIntrinsicID();
					if (id == Intrinsic::lifetime_start ||
					    id == Intrinsic::lifetime_end ||
					    id == Intrinsic::dbg_declare ||
					    id == Intrinsic::dbg_value ||
					    id == Intrinsic::dbg_assign) {
						continue;
					}
					if (isa<AnyMemSetInst>(II) && !II->isVolatile() &&
					    U.getOperandNo() == 0)
						continue;
					if ((isa<AnyMemCpyInst>(II) || isa<MemMoveInst>(II)) &&
					    !II->isVolatile() &&
					    (U.getOperandNo() == 0 || U.getOperandNo() == 1))
						continue;
					return false;
				} else if (auto *CB = dyn_cast<CallBase>(usr)) {
					if (CB->isCallee(&U))
						return false;
					auto *callee = CB->getCalledFunction();
					if (!callee || callee->isDeclaration())
						return false;
					unsigned argNo = CB->getArgOperandNo(&U);
					auto it = paramEscapes.find(callee);
					if (it == paramEscapes.end() || argNo >= it->second.size() ||
					    it->second[argNo])
						return false;
				} else {
					/* Return, PHI, Select, PtrToInt, Atomic, etc. */
					return false;
				}
			}
		}
		return true;
	}

	/* Returns true if Ptr derives directly from one of localAllocas via GEP/cast. */
	static bool pointsToLocalAlloca(const Value *Ptr,
					const std::unordered_set<const AllocaInst *> &localAllocas)
	{
		const Value *V = Ptr;
		while (V) {
			if (auto *AI = dyn_cast<AllocaInst>(V))
				return localAllocas.count(AI) != 0;
			if (auto *GEP = dyn_cast<GetElementPtrInst>(V))
				V = GEP->getPointerOperand();
			else if (auto *BC = dyn_cast<BitCastInst>(V))
				V = BC->getOperand(0);
			else if (auto *ASC = dyn_cast<AddrSpaceCastInst>(V))
				V = ASC->getOperand(0);
			else if (auto *FR = dyn_cast<FreezeInst>(V))
				V = FR->getOperand(0);
			else
				return false;
		}
		return false;
	}

	/* Ensure pointer is addrspace 0 for runtime calls. */
	Value *normalizePtr(IRBuilder<> &B, Value *P)
	{
		auto *ptrTy = PointerType::getUnqual(Ctx);
		if (P->getType() == ptrTy)
			return P;
		return B.CreateAddrSpaceCast(P, ptrTy);
	}

	/* Convert a scalar value (size <= 8) into i64. */
	Value *scalarToI64(IRBuilder<> &B, Value *V)
	{
		auto *i64Ty = Type::getInt64Ty(Ctx);
		if (isa<UndefValue>(V))
			return ConstantInt::get(i64Ty, 0);
		Type *ty = V->getType();
		if (ty->isIntegerTy(64))
			return V;
		if (ty->isIntegerTy())
			return B.CreateZExt(V, i64Ty);
		if (ty->isPointerTy())
			return B.CreatePtrToInt(V, i64Ty);
		if (ty->isFloatTy()) {
			Value *i32v = B.CreateBitCast(V, Type::getInt32Ty(Ctx));
			return B.CreateZExt(i32v, i64Ty);
		}
		if (ty->isDoubleTy())
			return B.CreateBitCast(V, i64Ty);
		return nullptr;
	}

	/* Convert an i64 value back into a scalar type (size <= 8). */
	Value *i64ToScalar(IRBuilder<> &B, Value *V64, Type *ty)
	{
		if (ty->isIntegerTy(64))
			return V64;
		if (ty->isIntegerTy())
			return B.CreateTrunc(V64, ty);
		if (ty->isPointerTy())
			return B.CreateIntToPtr(V64, ty);
		if (ty->isFloatTy()) {
			Value *i32v = B.CreateTrunc(V64, Type::getInt32Ty(Ctx));
			return B.CreateBitCast(i32v, ty);
		}
		if (ty->isDoubleTy())
			return B.CreateBitCast(V64, ty);
		return nullptr;
	}

	/* Create an uninstrumented entry-block scratch alloca for aggregate/wide loads/stores. */
	AllocaInst *createEntryScratchAlloca(Function &F, Type *ty)
	{
		IRBuilder<> EntryB(&F.getEntryBlock(), F.getEntryBlock().getFirstInsertionPt());
		return EntryB.CreateAlloca(ty, nullptr, "genmc.scratch");
	}

	void instrumentFunction(Function &F)
	{
		auto *i8Ty = Type::getInt8Ty(Ctx);
		auto *i32Ty = Type::getInt32Ty(Ctx);
		auto *i64Ty = Type::getInt64Ty(Ctx);

		/* Step A: Classify all AllocaInsts into strictly-local vs escaping. */
		std::unordered_set<const AllocaInst *> localAllocas;
		std::vector<AllocaInst *> escapingAllocas;
		for (auto &I : instructions(F)) {
			if (auto *AI = dyn_cast<AllocaInst>(&I)) {
				if (isStrictlyNonEscapingAlloca(AI))
					localAllocas.insert(AI);
				else
					escapingAllocas.push_back(AI);
			}
		}

		/* Step B: Snapshot instructions to instrument BEFORE mutating IR. */
		std::vector<LoadInst *> loads;
		std::vector<StoreInst *> stores;
		std::vector<AtomicCmpXchgInst *> cmpxchgs;
		std::vector<AtomicRMWInst *> rmws;
		std::vector<FenceInst *> fences;
		std::vector<MemIntrinsic *> memIntrinsics;
		std::vector<CallInst *> trapCalls;
		std::vector<CallInst *> memLibCalls;
		std::vector<CallInst *> noopThreadCalls;
		std::vector<ReturnInst *> returns;
		bool fnIsNoopThread =
			!forDetHV && !noopThreads.empty() && matchesNoopThreads(demangleClean(F.getName()));

		for (auto &I : instructions(F)) {
			if (auto *LI = dyn_cast<LoadInst>(&I)) {
				if (LI->isAtomic() ||
				    !pointsToLocalAlloca(LI->getPointerOperand(), localAllocas))
					loads.push_back(LI);
			} else if (auto *SI = dyn_cast<StoreInst>(&I)) {
				if (SI->isAtomic() ||
				    !pointsToLocalAlloca(SI->getPointerOperand(), localAllocas))
					stores.push_back(SI);
			} else if (auto *CX = dyn_cast<AtomicCmpXchgInst>(&I)) {
				cmpxchgs.push_back(CX);
			} else if (auto *RMW = dyn_cast<AtomicRMWInst>(&I)) {
				rmws.push_back(RMW);
			} else if (auto *FI = dyn_cast<FenceInst>(&I)) {
				fences.push_back(FI);
			} else if (auto *MI = dyn_cast<MemIntrinsic>(&I)) {
				if (auto *MC = dyn_cast<AnyMemCpyInst>(MI)) {
					if (!(pointsToLocalAlloca(MC->getRawDest(), localAllocas) &&
					      pointsToLocalAlloca(MC->getRawSource(), localAllocas)))
						memIntrinsics.push_back(MI);
				} else if (auto *MM = dyn_cast<MemMoveInst>(MI)) {
					if (!(pointsToLocalAlloca(MM->getRawDest(), localAllocas) &&
					      pointsToLocalAlloca(MM->getRawSource(), localAllocas)))
						memIntrinsics.push_back(MI);
				} else if (auto *MS = dyn_cast<AnyMemSetInst>(MI)) {
					if (!pointsToLocalAlloca(MS->getRawDest(), localAllocas))
						memIntrinsics.push_back(MI);
				}
			} else if (auto *CI = dyn_cast<CallInst>(&I)) {
				if (auto *II = dyn_cast<IntrinsicInst>(CI)) {
					auto id = II->getIntrinsicID();
					if (id == Intrinsic::trap || id == Intrinsic::ubsantrap)
						trapCalls.push_back(CI);
				} else {
					bool isMemLib = false;
					if (auto *callee = CI->getCalledFunction()) {
						auto name = callee->getName();
						if (name == "memcpy" || name == "memmove" ||
						    name == "memset") {
							memLibCalls.push_back(CI);
							isMemLib = true;
						} else if (forDetHV && callee->isDeclaration() &&
							   (name == "realloc" || name == "bcmp" ||
							    name == "memcmp" || name == "memchr" ||
							    name == "memrchr" || name == "strcmp" ||
							    name == "strncmp")) {
							memLibCalls.push_back(CI);
							isMemLib = true;
						}
					}
					if (!forDetHV && !isMemLib && !fnIsNoopThread &&
					    !CI->isInlineAsm() && callInlinedInNoopThread(CI)) {
						auto *callee = CI->getCalledFunction();
						if (!callee ||
						    !callee->getName().starts_with("__genmc_"))
							noopThreadCalls.push_back(CI);
					}
				}
			} else if (auto *RI = dyn_cast<ReturnInst>(&I)) {
				returns.push_back(RI);
			}
		}

		/* Step C0: Suppress thread creation inside --noop-threads functions/inlined sites. */
		if (fnIsNoopThread) {
			for (auto &I : instructions(F)) {
				if (auto *CI = dyn_cast<CallInst>(&I)) {
					if (CI->isMustTailCall())
						CI->setTailCallKind(CallInst::TCK_None);
				}
			}
			IRBuilder<> EntryB(&F.getEntryBlock(),
					   F.getEntryBlock().getFirstInsertionPt());
			EntryB.CreateCall(fnNoopThreadEnter);
			for (ReturnInst *RI : returns) {
				IRBuilder<> RetB(RI);
				RetB.CreateCall(fnNoopThreadExit);
			}
		} else {
			for (CallInst *CI : noopThreadCalls) {
				if (CI->isMustTailCall())
					CI->setTailCallKind(CallInst::TCK_None);
				IRBuilder<> PreB(CI);
				PreB.CreateCall(fnNoopThreadEnter);
				if (auto *next = CI->getNextNode()) {
					IRBuilder<> PostB(next);
					PostB.CreateCall(fnNoopThreadExit);
				}
			}
		}

		/* Step C: Rewrite escaping allocas to frame-scoped __genmc_rt_alloca. */
		if (!escapingAllocas.empty()) {
			/* Clear musttail on calls so __genmc_rt_frame_exit can precede ret */
			for (auto &I : instructions(F)) {
				if (auto *CI = dyn_cast<CallInst>(&I)) {
					if (CI->isMustTailCall())
						CI->setTailCallKind(CallInst::TCK_None);
				}
			}

			IRBuilder<> EntryB(&F.getEntryBlock(),
					   F.getEntryBlock().getFirstInsertionPt());
			Value *frameMark = EntryB.CreateCall(fnFrameEnter, {}, "genmc.fmark");

			for (AllocaInst *AI : escapingAllocas) {
				IRBuilder<> B(AI);
				uint64_t typeSize = DL.getTypeAllocSize(AI->getAllocatedType());
				Value *arrSize = AI->getArraySize();
				Value *count64 = arrSize->getType()->isIntegerTy(64)
							 ? arrSize
							 : B.CreateZExt(arrSize, i64Ty);
				Value *totalBytes =
					B.CreateMul(count64, ConstantInt::get(i64Ty, typeSize));
				/* Clamp 0-byte allocas to 1 byte (matches Interpreter) */
				Value *isZero =
					B.CreateICmpEQ(totalBytes, ConstantInt::get(i64Ty, 0));
				Value *allocBytes =
					B.CreateSelect(isZero, ConstantInt::get(i64Ty, 1), totalBytes);
				uint64_t align = std::max<uint64_t>(AI->getAlign().value(), 8);
				uint32_t locId = getLocId(AI);

				Value *ptr = B.CreateCall(
					fnAlloca,
					{allocBytes, ConstantInt::get(i64Ty, align),
					 ConstantInt::get(i32Ty, locId)});
				if (ptr->getType() != AI->getType())
					ptr = B.CreateAddrSpaceCast(ptr, AI->getType());
				/* Remove llvm.lifetime.start/end markers on AI (LLVM requires an
				 * AllocaInst or poison operand, never a CallInst). */
				std::vector<Instruction *> lifetimeUsers;
				for (User *U : AI->users()) {
					if (auto *II = dyn_cast<IntrinsicInst>(U)) {
						if (II->getIntrinsicID() == Intrinsic::lifetime_start ||
						    II->getIntrinsicID() == Intrinsic::lifetime_end)
							lifetimeUsers.push_back(II);
					}
				}
				for (Instruction *LU : lifetimeUsers)
					LU->eraseFromParent();
				AI->replaceAllUsesWith(ptr);
				AI->eraseFromParent();
			}

			for (ReturnInst *RI : returns) {
				IRBuilder<> B(RI);
				B.CreateCall(fnFrameExit, {frameMark});
			}
		}

		/* Step D: Instrument loads. */
		for (LoadInst *LI : loads) {
			Type *ty = LI->getType();
			uint64_t size = DL.getTypeStoreSize(ty);
			if (size == 0) {
				LI->replaceAllUsesWith(Constant::getNullValue(ty));
				LI->eraseFromParent();
				continue;
			}

			IRBuilder<> B(LI);
			Value *ptr = normalizePtr(B, LI->getPointerOperand());
			int ord = static_cast<int>(LI->getOrdering());
			int atype = getATypeCode(ty);
			uint32_t locId = getLocId(LI);
			int allowUninit = (moduleUsesNoundefLoads && !LI->isAtomic() &&
					   !LI->hasMetadata(LLVMContext::MD_noundef))
						  ? 1
						  : 0;

			Value *replacement = nullptr;
			if (size <= 8 && (ty->isIntegerTy() || ty->isPointerTy() ||
					  ty->isFloatTy() || ty->isDoubleTy())) {
				Value *raw = B.CreateCall(
					fnLoad,
					{ptr, ConstantInt::get(i32Ty, size),
					 ConstantInt::get(i32Ty, ord),
					 ConstantInt::get(i32Ty, atype),
					 ConstantInt::get(i32Ty, locId),
					 ConstantInt::get(i32Ty, allowUninit)});
				replacement = i64ToScalar(B, raw, ty);
			} else {
				AllocaInst *scratch = createEntryScratchAlloca(F, ty);
				B.CreateCall(fnLoadBytes,
					     {ptr, scratch, ConstantInt::get(i64Ty, size),
					      ConstantInt::get(i32Ty, ord),
					      ConstantInt::get(i32Ty, locId),
					      ConstantInt::get(i32Ty, allowUninit)});
				replacement = B.CreateLoad(ty, scratch);
			}

			LI->replaceAllUsesWith(replacement);
			LI->eraseFromParent();
		}

		/* Step E: Instrument stores. */
		for (StoreInst *SI : stores) {
			Value *val = SI->getValueOperand();
			Type *ty = val->getType();
			uint64_t size = DL.getTypeStoreSize(ty);
			if (size == 0) {
				SI->eraseFromParent();
				continue;
			}

			IRBuilder<> B(SI);
			Value *ptr = normalizePtr(B, SI->getPointerOperand());
			int ord = static_cast<int>(SI->getOrdering());
			int atype = getATypeCode(ty);
			uint32_t locId = getLocId(SI);

			if (size <= 8 && (ty->isIntegerTy() || ty->isPointerTy() ||
					  ty->isFloatTy() || ty->isDoubleTy())) {
				Value *v64 = scalarToI64(B, val);
				B.CreateCall(fnStore,
					     {ptr, v64, ConstantInt::get(i32Ty, size),
					      ConstantInt::get(i32Ty, ord),
					      ConstantInt::get(i32Ty, atype),
					      ConstantInt::get(i32Ty, locId)});
			} else {
				AllocaInst *scratch = createEntryScratchAlloca(F, ty);
				Value *safeVal = isa<UndefValue>(val) ? Constant::getNullValue(ty) : val;
				B.CreateStore(safeVal, scratch);
				B.CreateCall(fnStoreBytes,
					     {ptr, scratch, ConstantInt::get(i64Ty, size),
					      ConstantInt::get(i32Ty, ord),
					      ConstantInt::get(i32Ty, locId)});
			}

			SI->eraseFromParent();
		}

		/* Step F: Instrument AtomicCmpXchg. */
		for (AtomicCmpXchgInst *CX : cmpxchgs) {
			IRBuilder<> B(CX);
			Type *ty = CX->getCompareOperand()->getType();
			uint64_t size = DL.getTypeStoreSize(ty);
			Value *ptr = normalizePtr(B, CX->getPointerOperand());
			Value *cmp64 = scalarToI64(B, CX->getCompareOperand());
			Value *new64 = scalarToI64(B, CX->getNewValOperand());
			AllocaInst *okSlot = createEntryScratchAlloca(F, i8Ty);
			uint32_t locId = getLocId(CX);

			Value *old64 = B.CreateCall(
				fnCmpXchg,
				{ptr, cmp64, new64, ConstantInt::get(i32Ty, size),
				 ConstantInt::get(i32Ty, static_cast<int>(CX->getSuccessOrdering())),
				 ConstantInt::get(i32Ty, static_cast<int>(CX->getFailureOrdering())),
				 ConstantInt::get(i32Ty, getATypeCode(ty)), okSlot,
				 ConstantInt::get(i32Ty, locId)});
			Value *oldVal = i64ToScalar(B, old64, ty);
			Value *ok8 = B.CreateLoad(i8Ty, okSlot);
			Value *ok1 = B.CreateTrunc(ok8, Type::getInt1Ty(Ctx));

			Value *res = PoisonValue::get(CX->getType());
			res = B.CreateInsertValue(res, oldVal, 0);
			res = B.CreateInsertValue(res, ok1, 1);
			CX->replaceAllUsesWith(res);
			CX->eraseFromParent();
		}

		/* Step G: Instrument AtomicRMW. */
		for (AtomicRMWInst *RMW : rmws) {
			IRBuilder<> B(RMW);
			Type *ty = RMW->getType();
			uint64_t size = DL.getTypeStoreSize(ty);
			Value *ptr = normalizePtr(B, RMW->getPointerOperand());
			Value *val64 = scalarToI64(B, RMW->getValOperand());
			uint32_t locId = getLocId(RMW);
			uint32_t wattr = (!forDetHV && isArcRefcountInst(RMW))
						 ? static_cast<uint32_t>(WriteAttr::ArcRefcount)
						 : static_cast<uint32_t>(WriteAttr::None);

			Value *old64 = nullptr;
			if (!forDetHV && wattr != 0) {
				old64 = B.CreateCall(
					fnAtomicRMWAttr,
					{ptr, val64, ConstantInt::get(i32Ty, size),
					 ConstantInt::get(i32Ty,
							  static_cast<int>(RMW->getOperation())),
					 ConstantInt::get(i32Ty,
							  static_cast<int>(RMW->getOrdering())),
					 ConstantInt::get(i32Ty, getATypeCode(ty)),
					 ConstantInt::get(i32Ty, locId),
					 ConstantInt::get(i32Ty, wattr)});
			} else {
				old64 = B.CreateCall(
					fnAtomicRMW,
					{ptr, val64, ConstantInt::get(i32Ty, size),
					 ConstantInt::get(i32Ty,
							  static_cast<int>(RMW->getOperation())),
					 ConstantInt::get(i32Ty,
							  static_cast<int>(RMW->getOrdering())),
					 ConstantInt::get(i32Ty, getATypeCode(ty)),
					 ConstantInt::get(i32Ty, locId)});
			}
			Value *oldVal = i64ToScalar(B, old64, ty);
			RMW->replaceAllUsesWith(oldVal);
			RMW->eraseFromParent();
		}

		/* Step H: Instrument Fence. */
		for (FenceInst *FI : fences) {
			IRBuilder<> B(FI);
			B.CreateCall(fnFence,
				     {ConstantInt::get(i32Ty, static_cast<int>(FI->getOrdering())),
				      ConstantInt::get(i32Ty, getLocId(FI))});
			FI->eraseFromParent();
		}

		/* Step I: Instrument llvm.memcpy / llvm.memmove / llvm.memset intrinsics. */
		for (MemIntrinsic *MI : memIntrinsics) {
			IRBuilder<> B(MI);
			uint32_t locId = getLocId(MI);
			Value *dst = normalizePtr(B, MI->getRawDest());
			Value *len = MI->getLength();
			Value *len64 = len->getType()->isIntegerTy(64)
					       ? len
					       : B.CreateZExt(len, i64Ty);
			if (auto *MC = dyn_cast<AnyMemCpyInst>(MI)) {
				Value *src = normalizePtr(B, MC->getRawSource());
				B.CreateCall(fnMemcpy,
					     {dst, src, len64, ConstantInt::get(i32Ty, locId)});
			} else if (auto *MM = dyn_cast<MemMoveInst>(MI)) {
				Value *src = normalizePtr(B, MM->getRawSource());
				B.CreateCall(fnMemmove,
					     {dst, src, len64, ConstantInt::get(i32Ty, locId)});
			} else if (auto *MS = dyn_cast<AnyMemSetInst>(MI)) {
				Value *val = MS->getValue();
				Value *val8 = val->getType()->isIntegerTy(8)
						      ? val
						      : B.CreateTrunc(val, i8Ty);
				B.CreateCall(fnMemset,
					     {dst, val8, len64, ConstantInt::get(i32Ty, locId)});
			}
			MI->eraseFromParent();
		}

		/* Step J: Redirect direct calls to memcpy/memmove/memset (and in DetHV
		 * mode, external realloc/bcmp/memcmp/memchr/memrchr/strcmp/strncmp). */
		for (CallInst *CI : memLibCalls) {
			auto name = CI->getCalledFunction()->getName();
			IRBuilder<> B(CI);
			uint32_t locId = getLocId(CI);
			Value *ret = nullptr;
			if (name == "memcpy" || name == "memmove" || name == "memset") {
				if (CI->arg_size() < 3)
					continue;
				Value *dst = normalizePtr(B, CI->getArgOperand(0));
				Value *len = CI->getArgOperand(2);
				Value *len64 = len->getType()->isIntegerTy(64)
						       ? len
						       : B.CreateZExt(len, i64Ty);
				if (name == "memcpy") {
					Value *src = normalizePtr(B, CI->getArgOperand(1));
					ret = B.CreateCall(
						fnMemcpy,
						{dst, src, len64, ConstantInt::get(i32Ty, locId)});
				} else if (name == "memmove") {
					Value *src = normalizePtr(B, CI->getArgOperand(1));
					ret = B.CreateCall(
						fnMemmove,
						{dst, src, len64, ConstantInt::get(i32Ty, locId)});
				} else if (name == "memset") {
					Value *v = CI->getArgOperand(1);
					Value *v8 = v->getType()->isIntegerTy(8)
							    ? v
							    : B.CreateTrunc(v, i8Ty);
					ret = B.CreateCall(
						fnMemset,
						{dst, v8, len64, ConstantInt::get(i32Ty, locId)});
				}
			} else if (forDetHV && name == "realloc" && CI->arg_size() >= 2) {
				Value *p = normalizePtr(B, CI->getArgOperand(0));
				Value *sz = CI->getArgOperand(1);
				Value *sz64 = sz->getType()->isIntegerTy(64)
						      ? sz
						      : B.CreateZExt(sz, i64Ty);
				ret = B.CreateCall(fnRealloc, {p, sz64});
			} else if (forDetHV && (name == "bcmp" || name == "memcmp") &&
				   CI->arg_size() >= 3) {
				Value *a = normalizePtr(B, CI->getArgOperand(0));
				Value *b = normalizePtr(B, CI->getArgOperand(1));
				Value *n = CI->getArgOperand(2);
				Value *n64 = n->getType()->isIntegerTy(64)
						     ? n
						     : B.CreateZExt(n, i64Ty);
				ret = B.CreateCall(fnBcmp, {a, b, n64});
			} else if (forDetHV && (name == "memchr" || name == "memrchr") &&
				   CI->arg_size() >= 3) {
				Value *s = normalizePtr(B, CI->getArgOperand(0));
				Value *c = CI->getArgOperand(1);
				Value *c32 = c->getType()->isIntegerTy(32)
						     ? c
						     : B.CreateSExtOrTrunc(c, i32Ty);
				Value *n = CI->getArgOperand(2);
				Value *n64 = n->getType()->isIntegerTy(64)
						     ? n
						     : B.CreateZExt(n, i64Ty);
				ret = B.CreateCall(name == "memchr" ? fnMemchr : fnMemrchr,
						   {s, c32, n64});
			} else if (forDetHV && name == "strcmp" && CI->arg_size() >= 2) {
				Value *a = normalizePtr(B, CI->getArgOperand(0));
				Value *b = normalizePtr(B, CI->getArgOperand(1));
				ret = B.CreateCall(fnStrcmp, {a, b});
			} else if (forDetHV && name == "strncmp" && CI->arg_size() >= 3) {
				Value *a = normalizePtr(B, CI->getArgOperand(0));
				Value *b = normalizePtr(B, CI->getArgOperand(1));
				Value *n = CI->getArgOperand(2);
				Value *n64 = n->getType()->isIntegerTy(64)
						     ? n
						     : B.CreateZExt(n, i64Ty);
				ret = B.CreateCall(fnStrncmp, {a, b, n64});
			} else {
				continue;
			}
			if (!CI->getType()->isVoidTy() && ret)
				CI->replaceAllUsesWith(ret);
			CI->eraseFromParent();
		}

		/* Step K: Redirect llvm.trap / llvm.ubsantrap -> __genmc_rt_abort. */
		for (CallInst *CI : trapCalls) {
			IRBuilder<> B(CI);
			B.CreateCall(fnAbort);
			CI->eraseFromParent();
		}
	}

	void createEntryWrapper()
	{
		auto *voidTy = Type::getVoidTy(Ctx);
		auto *i32Ty = Type::getInt32Ty(Ctx);
		auto *ptrTy = PointerType::getUnqual(Ctx);

		/* Extract llvm.global_ctors once (sorted by priority) */
		std::vector<Function *> ctors;
		if (auto *ctorsGV = M.getNamedGlobal("llvm.global_ctors")) {
			if (!ctorsGV->isDeclaration() && !ctorsGV->hasLocalLinkage()) {
				if (auto *arr = dyn_cast<ConstantArray>(ctorsGV->getInitializer())) {
					std::vector<std::pair<uint32_t, Function *>> prioCtors;
					for (unsigned i = 0; i < arr->getNumOperands(); ++i) {
						auto *cs = dyn_cast<ConstantStruct>(arr->getOperand(i));
						if (!cs || cs->getNumOperands() < 2)
							continue;
						auto *prioC = dyn_cast<ConstantInt>(cs->getOperand(0));
						uint32_t prio = prioC ? prioC->getZExtValue() : 65535;
						Constant *fp = cs->getOperand(1)->stripPointerCasts();
						if (auto *cf = dyn_cast<Function>(fp))
							prioCtors.emplace_back(prio, cf);
					}
					std::stable_sort(prioCtors.begin(), prioCtors.end(),
							 [](const auto &a, const auto &b) {
								 return a.first < b.first;
							 });
					for (auto &[prio, cf] : prioCtors)
						ctors.push_back(cf);
				}
			}
			ctorsGV->eraseFromParent();
		}
		if (auto *dtorsGV = M.getNamedGlobal("llvm.global_dtors"))
			dtorsGV->eraseFromParent();

		/* Create one shared static argv = { "prog", nullptr } if any entry needs it */
		GlobalVariable *argvGV = nullptr;
		auto getArgvGV = [&]() -> GlobalVariable * {
			if (argvGV)
				return argvGV;
			Constant *progStr = ConstantDataArray::getString(Ctx, "prog", true);
			auto *progGV = new GlobalVariable(M, progStr->getType(), true,
							  GlobalValue::PrivateLinkage, progStr,
							  "__genmc_argv0");
			auto *argvArrTy = ArrayType::get(ptrTy, 2);
			Constant *argvInit = ConstantArray::get(
				argvArrTy, {progGV, ConstantPointerNull::get(ptrTy)});
			argvGV = new GlobalVariable(M, argvArrTy, true, GlobalValue::PrivateLinkage,
						    argvInit, "__genmc_argv");
			return argvGV;
		};

		std::vector<Constant *> entryWrappers;
		entryWrappers.reserve(entryFunNames.size());

		for (size_t idx = 0; idx < entryFunNames.size(); ++idx) {
			const auto &entryName = entryFunNames[idx];
			std::string lookupName =
				(renamedMain && entryName == "main") ? "__genmc_user_main" : entryName;
			Function *entryF = M.getFunction(lookupName);
			ERROR_ON(!entryF, "NativeInstrumentPass: Could not find entry function '" +
						  entryName + "'!\n");

			std::string wrapperSym = "__genmc_entry_wrapper_" + std::to_string(idx);
			meta.entryWrapperMap[entryName] = wrapperSym;
			meta.entryIndexMap[entryName] = static_cast<uint32_t>(idx);

			auto *wrapperF = Function::Create(FunctionType::get(voidTy, {}, false),
							  GlobalValue::ExternalLinkage, wrapperSym,
							  &M);
			entryWrappers.push_back(wrapperF);
			auto *BB = BasicBlock::Create(Ctx, "entry", wrapperF);
			IRBuilder<> B(BB);

			for (Function *cf : ctors)
				B.CreateCall(cf);

			unsigned nParams = entryF->getFunctionType()->getNumParams();
			CallInst *entryCall = nullptr;
			if (nParams == 0) {
				entryCall = B.CreateCall(entryF);
			} else if (nParams == 1) {
				if (Type *sretTy = entryF->getParamStructRetType(0)) {
					auto *sretBuf =
						B.CreateAlloca(sretTy, nullptr, "genmc.sret");
					sretBuf->setAlignment(Align(16));
					entryCall = B.CreateCall(entryF, {sretBuf});
					entryCall->addParamAttr(
						0, Attribute::getWithStructRetType(Ctx, sretTy));
				} else if (entryF->getArg(0)->getType()->isPointerTy()) {
					auto *argBuf = B.CreateAlloca(
						ArrayType::get(Type::getInt8Ty(Ctx), 64), nullptr,
						"genmc.arg0");
					argBuf->setAlignment(Align(16));
					entryCall = B.CreateCall(entryF, {argBuf});
				} else {
					entryCall = B.CreateCall(entryF, {ConstantInt::get(i32Ty, 1)});
				}
			} else if (nParams == 2) {
				entryCall = B.CreateCall(entryF,
							 {ConstantInt::get(i32Ty, 1), getArgvGV()});
			} else {
				entryCall = B.CreateCall(entryF,
							 {ConstantInt::get(i32Ty, 1), getArgvGV(),
							  ConstantPointerNull::get(ptrTy)});
			}
			if (entryCall)
				entryCall->setCallingConv(entryF->getCallingConv());
			B.CreateRetVoid();
		}

		auto *i64Ty = Type::getInt64Ty(Ctx);
		auto *entryArrTy = ArrayType::get(ptrTy, entryWrappers.size());
		new GlobalVariable(M, entryArrTy, true, GlobalValue::ExternalLinkage,
				   ConstantArray::get(entryArrTy, entryWrappers),
				   "__genmc_entry_table");
		new GlobalVariable(M, i64Ty, true, GlobalValue::ExternalLinkage,
				   ConstantInt::get(i64Ty, entryWrappers.size()),
				   "__genmc_entry_count");
		new GlobalVariable(M, i64Ty, true, GlobalValue::ExternalLinkage,
				   ConstantInt::get(i64Ty, meta.tlsBlockSize),
				   "__genmc_tls_block_size");
	}

	void emitDescriptorTables()
	{
		auto *ptrTy = PointerType::getUnqual(Ctx);
		auto *i8Ty = Type::getInt8Ty(Ctx);
		auto *i64Ty = Type::getInt64Ty(Ctx);
		auto *padTy = ArrayType::get(i8Ty, 5);

		/* NativeGlobalDesc = { ptr, i64, i64, ptr, i8, i8, i8, [5 x i8] } */
		auto *gvDescTy = StructType::get(Ctx, {ptrTy, i64Ty, i64Ty, ptrTy, i8Ty, i8Ty, i8Ty,
						       padTy});

		/* Collect existing defined globals BEFORE creating name strings & tables. */
		std::vector<GlobalVariable *> existingGlobals;
		for (auto &GV : M.globals()) {
			if (GV.isDeclaration())
				continue;
			if (GV.hasAppendingLinkage())
				continue;
			auto name = GV.getName();
			if (name.starts_with("llvm.") || name == "__genmc_entry_table" ||
			    name == "__genmc_entry_count" || name == "__genmc_tls_block_size")
				continue;
			if (!GV.getValueType()->isSized())
				continue;
			existingGlobals.push_back(&GV);
		}

		Constant *zeroPad = ConstantAggregateZero::get(padTy);
		std::vector<Constant *> globalEntries;
		globalEntries.reserve(existingGlobals.size());

		for (GlobalVariable *GV : existingGlobals) {
			uint64_t size = DL.getTypeAllocSize(GV->getValueType());
			if (size == 0)
				continue;

			auto tlsIt = tlsInitOffsets.find(GV);
			bool isTlsInit = (tlsIt != tlsInitOffsets.end());
			uint64_t tlsOff = isTlsInit ? tlsIt->second : 0;
			bool isConst = GV->isConstant() && !isTlsInit;
			bool isInternal = (GV->getAddressSpace() == 42);

			Constant *nameStr = ConstantDataArray::getString(Ctx, GV->getName(), true);
			auto *nameGV = new GlobalVariable(M, nameStr->getType(), true,
							  GlobalValue::PrivateLinkage, nameStr,
							  "__genmc_gvname");

			Constant *addrC = GV;
			if (GV->getType() != ptrTy)
				addrC = ConstantExpr::getAddrSpaceCast(GV, ptrTy);

			globalEntries.push_back(ConstantStruct::get(
				gvDescTy, {addrC, ConstantInt::get(i64Ty, size),
					   ConstantInt::get(i64Ty, tlsOff), nameGV,
					   ConstantInt::get(i8Ty, isConst ? 1 : 0),
					   ConstantInt::get(i8Ty, isTlsInit ? 1 : 0),
					   ConstantInt::get(i8Ty, isInternal ? 1 : 0), zeroPad}));
		}

		auto *gvTableTy = ArrayType::get(gvDescTy, globalEntries.size());
		new GlobalVariable(M, gvTableTy, true, GlobalValue::ExternalLinkage,
				   ConstantArray::get(gvTableTy, globalEntries),
				   "__genmc_global_table");
		new GlobalVariable(M, i64Ty, true, GlobalValue::ExternalLinkage,
				   ConstantInt::get(i64Ty, globalEntries.size()),
				   "__genmc_global_count");

		/* NativeFuncDesc = { ptr, ptr } */
		auto *fnDescTy = StructType::get(Ctx, {ptrTy, ptrTy});
		std::unordered_set<std::string> entrySet(entryFunNames.begin(),
							 entryFunNames.end());
		std::vector<Constant *> funcEntries;
		for (auto &F : M) {
			if (F.isDeclaration() || F.isIntrinsic())
				continue;
			if (!F.hasAddressTaken() && !entrySet.count(F.getName().str()))
				continue;
			Constant *nameStr = ConstantDataArray::getString(Ctx, F.getName(), true);
			auto *nameGV = new GlobalVariable(M, nameStr->getType(), true,
							  GlobalValue::PrivateLinkage, nameStr,
							  "__genmc_fnname");
			funcEntries.push_back(ConstantStruct::get(fnDescTy, {&F, nameGV}));
		}

		auto *fnTableTy = ArrayType::get(fnDescTy, funcEntries.size());
		new GlobalVariable(M, fnTableTy, true, GlobalValue::ExternalLinkage,
				   ConstantArray::get(fnTableTy, funcEntries),
				   "__genmc_func_table");
		new GlobalVariable(M, i64Ty, true, GlobalValue::ExternalLinkage,
				   ConstantInt::get(i64Ty, funcEntries.size()),
				   "__genmc_func_count");
	}
};

} /* anonymous namespace */

NativeInstrumentMeta instrumentModuleForNative(Module &M,
					       const std::vector<std::string> &entryFunNames,
					       bool forDetHV,
					       const std::vector<std::string> &noopThreads)
{
	NativeInstrumenter inst(M, entryFunNames, forDetHV, noopThreads);
	return inst.run();
}

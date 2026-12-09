/*
 * GenMC -- Generic Model Checking.
 *
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation; either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program; if not, you can access it online at
 * http://www.gnu.org/licenses/gpl-3.0.html.
 *
 * Author: Michalis Kokologiannakis <michalis@mpi-sws.org>
 */

#include "LLVMModule.hpp"
#include "../Error.hpp"
#include "../SExprVisitor.hpp"
#include "Transforms/BypassRustRuntimePass.hpp"
#include "Transforms/RewriteFutexSyscallPass.hpp"
#include "Transforms/BisimilarityCheckerPass.hpp"
#include "Transforms/CallInfoCollectionPass.hpp"
#include "Transforms/CodeCondenserPass.hpp"
#include "Transforms/ConfirmationAnnotationPass.hpp"
#include "Transforms/DeclareInternalsPass.hpp"
#include "Transforms/DefineLibcFunsPass.hpp"
#include "Transforms/FixRustAllocLTOPass.hpp"
#include "Transforms/EliminateAnnotationsPass.hpp"
#include "Transforms/EliminateCASPHIsPass.hpp"
#include "Transforms/EliminateCastsPass.hpp"
#include "Transforms/EliminateRedundantInstPass.hpp"
#include "Transforms/EliminateUnusedCodePass.hpp"
#include "Transforms/EscapeCheckerPass.hpp"
#include "Transforms/FunctionInlinerPass.hpp"
#include "Transforms/InsertUndefs.hpp"
#include "Transforms/IntrinsicLoweringPass.hpp"
#include "Transforms/LoadAnnotationPass.hpp"
#include "Transforms/LocalSimplifyCFGPass.hpp"
#include "Transforms/LoopJumpThreadingPass.hpp"
#include "Transforms/LoopUnrollPass.hpp"
#include "Transforms/MDataCollectionPass.hpp"
#include "Transforms/MMDetectorPass.hpp"
#include "Transforms/PromoteMemIntrinsicPass.hpp"
#include "Transforms/PromoteMemMove.hpp"
#include "Transforms/PromoteMemcpy.hpp"
#include "Transforms/PromotePause.hpp"
#include "Transforms/PropagateAssumesPass.hpp"
#include "Transforms/SpinAssumePass.hpp"
#include "Transforms/FoldInterpreterUnsupportedConstants.hpp"

#include <llvm/Analysis/AliasAnalysis.h>
#include <llvm/Analysis/BasicAliasAnalysis.h>
#include <llvm/Analysis/GlobalsModRef.h>
#include <llvm/Analysis/TypeBasedAliasAnalysis.h>
#include <llvm/Bitcode/BitcodeReader.h>
#include <llvm/Bitcode/BitcodeWriter.h>
#include <llvm/Demangle/Demangle.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/IRPrintingPasses.h>
#include <llvm/IR/InstIterator.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/PassManager.h>
#include <llvm/IR/Verifier.h>
#include <llvm/IRReader/IRReader.h>
#include <llvm/Passes/PassBuilder.h>
#if __has_include(<llvm/Plugins/PassPlugin.h>)
#include <llvm/Plugins/PassPlugin.h>
#else
#include <llvm/Passes/PassPlugin.h>
#endif
#include <llvm/Support/Debug.h>
#include <llvm/Support/FileSystem.h>
#include <llvm/Support/MemoryBuffer.h>
#include <llvm/Support/raw_ostream.h>
#include <llvm/Transforms/IPO/AlwaysInliner.h>
#include <llvm/Transforms/IPO/DeadArgumentElimination.h>
#include <llvm/Transforms/IPO/GlobalDCE.h>
#include <llvm/Transforms/IPO/Internalize.h>
#include <llvm/Transforms/InstCombine/InstCombine.h>
#include <llvm/CodeGen/ExpandReductions.h>
#include <llvm/Transforms/Scalar/JumpThreading.h>
#include <llvm/Transforms/Scalar/Scalarizer.h>
#include <llvm/Transforms/Scalar/SROA.h>
#include <llvm/Transforms/Utils/Mem2Reg.h>
#include <cctype>
#include <chrono>
#include <unordered_map>
#include <unordered_set>

namespace LLVMModule {

namespace {

static std::string stripLtoCloneSuffix(std::string s)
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

static bool hasOnlyUncondBranchTo(llvm::BasicBlock *BB, llvm::BasicBlock *expectedPred,
				  llvm::BasicBlock *expectedTarget)
{
	if (BB->getSinglePredecessor() != expectedPred)
		return false;
	if (BB->size() != 1)
		return false;
	auto *br = llvm::dyn_cast<llvm::BranchInst>(BB->getTerminator());
	return br && br->isUnconditional() && br->getSuccessor(0) == expectedTarget;
}

struct StdMutexLockMatch {
	llvm::Function *F = nullptr;
	llvm::BasicBlock *fastBB = nullptr;
	llvm::BasicBlock *slowBB = nullptr;
	llvm::BasicBlock *otherSucc = nullptr;
	llvm::BasicBlock *contBB = nullptr;
	llvm::Value *mutexPtr = nullptr;
};

static bool matchStdMutexLock(llvm::Function &F, StdMutexLockMatch &out)
{
	llvm::CallInst *contendedCall = nullptr;
	for (auto &I : llvm::instructions(F)) {
		if (auto *CI = llvm::dyn_cast<llvm::CallInst>(&I)) {
			auto *callee = CI->getCalledFunction();
			if (!callee)
				continue;
			auto dem = stripLtoCloneSuffix(llvm::demangle(callee->getName().str()));
			if (dem.ends_with("::futex::Mutex>::lock_contended")) {
				if (contendedCall)
					return false;
				contendedCall = CI;
			}
		}
	}
	if (!contendedCall || contendedCall->arg_size() != 1)
		return false;

	auto *mutexPtr = contendedCall->getArgOperand(0);
	if (!llvm::isa<llvm::Argument>(mutexPtr) || !mutexPtr->getType()->isPointerTy())
		return false;

	auto *slowBB = contendedCall->getParent();
	auto *fastBB = slowBB->getSinglePredecessor();
	if (!fastBB || fastBB != &F.getEntryBlock())
		return false;

	auto *br = llvm::dyn_cast<llvm::BranchInst>(fastBB->getTerminator());
	if (!br || !br->isConditional())
		return false;

	auto *slowBr = llvm::dyn_cast<llvm::BranchInst>(slowBB->getTerminator());
	if (!slowBr || !slowBr->isUnconditional())
		return false;
	auto *contBB = slowBr->getSuccessor(0);
	if (!contBB->phis().empty())
		return false;

	auto *otherSucc = (br->getSuccessor(0) == slowBB) ? br->getSuccessor(1) : br->getSuccessor(0);
	if (otherSucc != contBB && !hasOnlyUncondBranchTo(otherSucc, fastBB, contBB))
		return false;

	auto inRemovedRegion = [&](llvm::BasicBlock *BB) {
		return BB == fastBB || BB == slowBB || (otherSucc != contBB && BB == otherSucc);
	};
	for (auto *BB : {fastBB, slowBB}) {
		for (auto &I : *BB) {
			for (auto *U : I.users()) {
				auto *UI = llvm::dyn_cast<llvm::Instruction>(U);
				if (!UI || !inRemovedRegion(UI->getParent()))
					return false;
			}
		}
	}

	out = {&F, fastBB, slowBB, otherSucc, contBB, mutexPtr};
	return true;
}

struct StdMutexDropMatch {
	llvm::Function *F = nullptr;
	llvm::BasicBlock *unlockBB = nullptr;
	llvm::BasicBlock *wakeBB = nullptr;
	llvm::BasicBlock *otherSucc = nullptr;
	llvm::BasicBlock *doneBB = nullptr;
	llvm::AtomicRMWInst *xchg = nullptr;
	llvm::Value *mutexPtr = nullptr;
};

static bool matchStdMutexDrop(llvm::Function &F, StdMutexDropMatch &out)
{
	llvm::CallInst *wakeCall = nullptr;
	for (auto &I : llvm::instructions(F)) {
		if (auto *CI = llvm::dyn_cast<llvm::CallInst>(&I)) {
			auto *callee = CI->getCalledFunction();
			if (!callee)
				continue;
			auto dem = stripLtoCloneSuffix(llvm::demangle(callee->getName().str()));
			if (dem.ends_with("::futex::Mutex>::wake")) {
				if (wakeCall)
					return false;
				wakeCall = CI;
			}
		}
	}
	if (!wakeCall || wakeCall->arg_size() != 1)
		return false;

	auto *mutexPtr = wakeCall->getArgOperand(0);
	auto *wakeBB = wakeCall->getParent();
	auto *unlockBB = wakeBB->getSinglePredecessor();
	if (!unlockBB)
		return false;

	auto *br = llvm::dyn_cast<llvm::BranchInst>(unlockBB->getTerminator());
	if (!br || !br->isConditional())
		return false;

	auto *wakeBr = llvm::dyn_cast<llvm::BranchInst>(wakeBB->getTerminator());
	if (!wakeBr || !wakeBr->isUnconditional())
		return false;
	auto *doneBB = wakeBr->getSuccessor(0);
	if (!doneBB->phis().empty())
		return false;

	auto *otherSucc = (br->getSuccessor(0) == wakeBB) ? br->getSuccessor(1) : br->getSuccessor(0);
	if (otherSucc != doneBB && !hasOnlyUncondBranchTo(otherSucc, unlockBB, doneBB))
		return false;

	llvm::AtomicRMWInst *xchg = nullptr;
	for (auto &I : *unlockBB) {
		if (auto *RMW = llvm::dyn_cast<llvm::AtomicRMWInst>(&I)) {
			auto *val = llvm::dyn_cast<llvm::ConstantInt>(RMW->getValOperand());
			if (RMW->getOperation() == llvm::AtomicRMWInst::Xchg &&
			    RMW->getPointerOperand() == mutexPtr && val && val->isZero()) {
				if (xchg)
					return false;
				xchg = RMW;
			}
		}
	}
	if (!xchg)
		return false;

	/* Verify xchg and its users stay strictly inside unlockBB */
	std::vector<llvm::Instruction *> work = {xchg};
	std::unordered_set<llvm::Instruction *> seen = {xchg};
	while (!work.empty()) {
		auto *cur = work.back();
		work.pop_back();
		for (auto *U : cur->users()) {
			auto *UI = llvm::dyn_cast<llvm::Instruction>(U);
			if (!UI || UI->getParent() != unlockBB)
				return false;
			if (seen.insert(UI).second)
				work.push_back(UI);
		}
	}

	out = {&F, unlockBB, wakeBB, otherSucc, doneBB, xchg, mutexPtr};
	return true;
}

static std::string extractFirstGenericArg(const std::string &dem, size_t ltPos)
{
	if (ltPos >= dem.size() || dem[ltPos] != '<')
		return {};
	int depth = 0;
	size_t start = ltPos + 1;
	for (size_t i = start; i < dem.size(); ++i) {
		char c = dem[i];
		if (c == '<') {
			++depth;
		} else if (c == '>') {
			if (depth == 0)
				return dem.substr(start, i - start);
			--depth;
		} else if (c == ',' && depth == 0) {
			return dem.substr(start, i - start);
		}
	}
	return {};
}

static bool lowerRustMutexes(llvm::Module &mod, bool trace, bool skipCryptoOverrides = false)
{
	bool hasGlobalStdCondvar = false;
	std::unordered_set<std::string> condvarMutexTypes;
	bool hasParkingLotCondvar = false;
	for (auto &F : mod) {
		if (F.isDeclaration())
			continue;
		auto dem = stripLtoCloneSuffix(llvm::demangle(F.getName().str()));
		if (dem.find("std::sync::") != std::string::npos) {
			auto pos = dem.find("condvar::Condvar>::wait");
			if (pos != std::string::npos) {
				auto lt = dem.find("::<", pos);
				auto T = (lt != std::string::npos)
						 ? extractFirstGenericArg(dem, lt + 2)
						 : std::string{};
				if (!T.empty())
					condvarMutexTypes.insert(T);
				else
					hasGlobalStdCondvar = true;
			}
		} else if (dem.find("futex::Condvar>::wait") != std::string::npos) {
			/* Only force global fallback if called outside std::sync::*::condvar::Condvar */
			for (auto *U : F.users()) {
				auto *CI = llvm::dyn_cast<llvm::CallBase>(U);
				auto *caller = CI ? CI->getFunction() : nullptr;
				if (!caller) {
					hasGlobalStdCondvar = true;
					break;
				}
				auto cdem = stripLtoCloneSuffix(llvm::demangle(caller->getName().str()));
				if (cdem.find("condvar::Condvar>::wait") == std::string::npos &&
				    cdem.find("futex::Condvar>::wait") == std::string::npos) {
					hasGlobalStdCondvar = true;
					break;
				}
			}
		}
		if (dem.find("parking_lot::condvar::Condvar>::wait") != std::string::npos)
			hasParkingLotCondvar = true;
	}

	auto &ctx = mod.getContext();
	auto *ptrTy = llvm::PointerType::getUnqual(ctx);
	auto *i8Ty = llvm::Type::getInt8Ty(ctx);
	auto *i32Ty = llvm::Type::getInt32Ty(ctx);
	auto getFn = [&](const char *name, llvm::Type *retTy) -> llvm::FunctionCallee {
		return mod.getOrInsertFunction(name, llvm::FunctionType::get(retTy, {ptrTy}, false));
	};

	size_t loweredPl = 0;
	size_t loweredStd = 0;
	size_t loweredSha = 0;

	/* 0. Lower sha2::sha256::compress256, blake3::portable::compress_{in_place,xof},
	 * and reed_solomon_erasure::galois_8::mul_slice* to exact native crypto intrinsics
	 * in interpreter and --native modes (skipped in --dethv where guest runs native). */
	if (!skipCryptoOverrides) {
		auto *i64Ty = llvm::Type::getInt64Ty(ctx);
		auto *voidTy = llvm::Type::getVoidTy(ctx);
		auto shaFn = mod.getOrInsertFunction(
			"__VERIFIER_sha256_compress",
			llvm::FunctionType::get(voidTy, {ptrTy, ptrTy, i64Ty}, false));
		auto blake3InPlaceFn = mod.getOrInsertFunction(
			"__VERIFIER_blake3_compress_in_place",
			llvm::FunctionType::get(voidTy, {ptrTy, ptrTy, i8Ty, i64Ty, i8Ty}, false));
		auto blake3XofFn = mod.getOrInsertFunction(
			"__VERIFIER_blake3_compress_xof",
			llvm::FunctionType::get(voidTy, {ptrTy, ptrTy, ptrTy, i8Ty, i64Ty, i8Ty}, false));
		auto gf256MulFn = mod.getOrInsertFunction(
			"__VERIFIER_gf256_mul_slice",
			llvm::FunctionType::get(voidTy, {i8Ty, ptrTy, i64Ty, ptrTy, i64Ty}, false));
		auto gf256MulXorFn = mod.getOrInsertFunction(
			"__VERIFIER_gf256_mul_slice_xor",
			llvm::FunctionType::get(voidTy, {i8Ty, ptrTy, i64Ty, ptrTy, i64Ty}, false));
		for (auto &F : mod) {
			if (F.isDeclaration() || !F.getReturnType()->isVoidTy())
				continue;
			auto dem = stripLtoCloneSuffix(llvm::demangle(F.getName().str()));
			if (dem == "sha2::sha256::compress256" && F.arg_size() == 3 &&
			    F.getArg(0)->getType()->isPointerTy() &&
			    F.getArg(1)->getType()->isPointerTy() &&
			    F.getArg(2)->getType()->isIntegerTy(64)) {
				F.deleteBody();
				auto *BB = llvm::BasicBlock::Create(ctx, "entry", &F);
				llvm::IRBuilder<> B(BB);
				B.CreateCall(shaFn, {F.getArg(0), F.getArg(1), F.getArg(2)});
				B.CreateRetVoid();
				++loweredSha;
			} else if (dem == "blake3::portable::compress_in_place" &&
				   F.arg_size() == 5 &&
				   F.getArg(0)->getType()->isPointerTy() &&
				   F.getArg(1)->getType()->isPointerTy() &&
				   F.getArg(2)->getType()->isIntegerTy(8) &&
				   F.getArg(3)->getType()->isIntegerTy(64) &&
				   F.getArg(4)->getType()->isIntegerTy(8)) {
				F.deleteBody();
				auto *BB = llvm::BasicBlock::Create(ctx, "entry", &F);
				llvm::IRBuilder<> B(BB);
				B.CreateCall(blake3InPlaceFn,
					     {F.getArg(0), F.getArg(1), F.getArg(2), F.getArg(3),
					      F.getArg(4)});
				B.CreateRetVoid();
				++loweredSha;
			} else if ((dem == "blake3::portable::compress_xof" ||
				    dem == "<blake3::platform::Platform>::compress_xof") &&
				   F.arg_size() == 6 &&
				   F.getArg(0)->getType()->isPointerTy() &&
				   F.getArg(1)->getType()->isPointerTy() &&
				   F.getArg(2)->getType()->isPointerTy() &&
				   F.getArg(3)->getType()->isIntegerTy(8) &&
				   F.getArg(4)->getType()->isIntegerTy(64) &&
				   F.getArg(5)->getType()->isIntegerTy(8)) {
				F.deleteBody();
				auto *BB = llvm::BasicBlock::Create(ctx, "entry", &F);
				llvm::IRBuilder<> B(BB);
				B.CreateCall(blake3XofFn,
					     {F.getArg(0), F.getArg(1), F.getArg(2), F.getArg(3),
					      F.getArg(4), F.getArg(5)});
				B.CreateRetVoid();
				++loweredSha;
			} else if ((dem == "reed_solomon_erasure::galois_8::mul_slice" ||
				    dem == "reed_solomon_erasure::galois_8::mul_slice_xor" ||
				    dem == "<reed_solomon_erasure::galois_8::Field as reed_solomon_erasure::field::Field>::mul_slice" ||
				    dem == "<reed_solomon_erasure::galois_8::Field as reed_solomon_erasure::field::Field>::mul_slice_add") &&
				   F.arg_size() == 5 &&
				   F.getArg(0)->getType()->isIntegerTy(8) &&
				   F.getArg(1)->getType()->isPointerTy() &&
				   F.getArg(2)->getType()->isIntegerTy(64) &&
				   F.getArg(3)->getType()->isPointerTy() &&
				   F.getArg(4)->getType()->isIntegerTy(64)) {
				bool isPlain =
					(dem == "reed_solomon_erasure::galois_8::mul_slice" ||
					 dem == "<reed_solomon_erasure::galois_8::Field as reed_solomon_erasure::field::Field>::mul_slice");
				auto fn = isPlain ? gf256MulFn : gf256MulXorFn;
				F.deleteBody();
				auto *BB = llvm::BasicBlock::Create(ctx, "entry", &F);
				llvm::IRBuilder<> B(BB);
				B.CreateCall(fn, {F.getArg(0), F.getArg(1), F.getArg(2),
						  F.getArg(3), F.getArg(4)});
				B.CreateRetVoid();
				++loweredSha;
			}
		}
	}

	/* 1. Lower parking_lot::RawMutex and RawFairMutex (1-byte AtomicU8) */
	if (!hasParkingLotCondvar) {
		auto plLockFn = getFn("__VERIFIER_mutex_lock_u8", i8Ty);
		auto plUnlockFn = getFn("__VERIFIER_mutex_unlock_u8", i8Ty);
		auto plTrylockFn = getFn("__VERIFIER_mutex_trylock_u8", i8Ty);

		for (auto &F : mod) {
			if (F.isDeclaration() || F.arg_size() != 1 ||
			    !F.getArg(0)->getType()->isPointerTy())
				continue;
			auto dem = stripLtoCloneSuffix(llvm::demangle(F.getName().str()));
			bool isPlLock =
				dem == "<parking_lot::raw_mutex::RawMutex as lock_api::mutex::RawMutex>::lock" ||
				dem == "<parking_lot::raw_fair_mutex::RawFairMutex as lock_api::mutex::RawMutex>::lock";
			bool isPlUnlock =
				dem == "<parking_lot::raw_mutex::RawMutex as lock_api::mutex::RawMutex>::unlock" ||
				dem == "<parking_lot::raw_mutex::RawMutex as lock_api::mutex::RawMutexFair>::unlock_fair" ||
				dem == "<parking_lot::raw_fair_mutex::RawFairMutex as lock_api::mutex::RawMutex>::unlock" ||
				dem == "<parking_lot::raw_fair_mutex::RawFairMutex as lock_api::mutex::RawMutexFair>::unlock_fair";
			bool isPlTrylock =
				dem == "<parking_lot::raw_mutex::RawMutex as lock_api::mutex::RawMutex>::try_lock" ||
				dem == "<parking_lot::raw_fair_mutex::RawFairMutex as lock_api::mutex::RawMutex>::try_lock";

			if (isPlLock && F.getReturnType()->isVoidTy()) {
				F.deleteBody();
				auto *BB = llvm::BasicBlock::Create(ctx, "entry", &F);
				llvm::IRBuilder<> B(BB);
				B.CreateCall(plLockFn, {F.getArg(0)});
				B.CreateRetVoid();
				++loweredPl;
			} else if (isPlUnlock && F.getReturnType()->isVoidTy()) {
				F.deleteBody();
				auto *BB = llvm::BasicBlock::Create(ctx, "entry", &F);
				llvm::IRBuilder<> B(BB);
				B.CreateCall(plUnlockFn, {F.getArg(0)});
				B.CreateRetVoid();
				++loweredPl;
			} else if (isPlTrylock && F.getReturnType()->isIntegerTy(1)) {
				F.deleteBody();
				auto *BB = llvm::BasicBlock::Create(ctx, "entry", &F);
				llvm::IRBuilder<> B(BB);
				auto *r = B.CreateCall(plTrylockFn, {F.getArg(0)});
				auto *ok = B.CreateICmpEQ(r, llvm::ConstantInt::get(i8Ty, 0));
				B.CreateRet(ok);
				++loweredPl;
			}
		}

		/* Also lower -O3-inlined parking_lot RawMutex/RawFairMutex fast+slow patterns:
		 *   %cx = cmpxchg [weak] ptr %lock, i8 0->1 (or 1->0)
		 *   %ok = extractvalue %cx, 1
		 *   br i1 %ok, label %contBB, label %slowBB
		 *   slowBB: call void @RawMutex::{lock_slow,unlock_slow,unlock_fair_slow}(%lock)
		 *           br label %contBB */
		std::vector<std::pair<llvm::CallInst *, bool>> inlinedPlSlowCalls;
		for (auto &F : mod) {
			if (F.isDeclaration() || F.arg_size() != 1 ||
			    !F.getArg(0)->getType()->isPointerTy() || !F.getReturnType()->isVoidTy())
				continue;
			auto dem = stripLtoCloneSuffix(llvm::demangle(F.getName().str()));
			bool isSlowLock =
				dem == "<parking_lot::raw_mutex::RawMutex>::lock_slow" ||
				dem == "<parking_lot::raw_fair_mutex::RawFairMutex>::lock_slow";
			bool isSlowUnlock =
				dem == "<parking_lot::raw_mutex::RawMutex>::unlock_slow" ||
				dem == "<parking_lot::raw_mutex::RawMutex>::unlock_fair_slow" ||
				dem == "<parking_lot::raw_fair_mutex::RawFairMutex>::unlock_slow" ||
				dem == "<parking_lot::raw_fair_mutex::RawFairMutex>::unlock_fair_slow";
			if (!isSlowLock && !isSlowUnlock)
				continue;
			for (auto *U : F.users()) {
				if (auto *CI = llvm::dyn_cast<llvm::CallInst>(U)) {
					if (CI->getCalledFunction() == &F && CI->arg_size() == 1)
						inlinedPlSlowCalls.emplace_back(CI, isSlowLock);
				}
			}
		}

		for (auto &[CI, isLock] : inlinedPlSlowCalls) {
			auto *slowBB = CI->getParent();
			auto *slowBr = llvm::dyn_cast<llvm::BranchInst>(slowBB->getTerminator());
			if (!slowBr || !slowBr->isUnconditional())
				continue;
			auto *contBB = slowBr->getSuccessor(0);
			/* Ensure slowBB contains only PHIs, CI, non-side-effect intrinsics, and slowBr. */
			bool slowClean = true;
			for (auto &I : *slowBB) {
				if (&I == CI || &I == slowBr || llvm::isa<llvm::PHINode>(&I))
					continue;
				if (auto *II = llvm::dyn_cast<llvm::IntrinsicInst>(&I)) {
					auto id = II->getIntrinsicID();
					if (id == llvm::Intrinsic::lifetime_start ||
					    id == llvm::Intrinsic::lifetime_end ||
					    id == llvm::Intrinsic::experimental_noalias_scope_decl)
						continue;
				}
				slowClean = false;
				break;
			}
			if (!slowClean)
				continue;

			llvm::SmallVector<llvm::BasicBlock *, 4> preds(llvm::predecessors(slowBB));
			if (preds.empty())
				continue;

			struct PredMatch {
				llvm::BasicBlock *predBB;
				llvm::AtomicCmpXchgInst *cx;
				llvm::ExtractValueInst *ok;
				llvm::Value *lockPtr;
			};
			llvm::SmallVector<PredMatch, 4> matches;
			bool allMatch = true;
			for (auto *predBB : preds) {
				auto *pbr = llvm::dyn_cast<llvm::BranchInst>(predBB->getTerminator());
				if (!pbr || !pbr->isConditional() || pbr->getSuccessor(0) != contBB ||
				    pbr->getSuccessor(1) != slowBB) {
					allMatch = false;
					break;
				}
				auto *ok = llvm::dyn_cast<llvm::ExtractValueInst>(pbr->getCondition());
				if (!ok || ok->getNumIndices() != 1 || ok->getIndices()[0] != 1) {
					allMatch = false;
					break;
				}
				auto *cx = llvm::dyn_cast<llvm::AtomicCmpXchgInst>(
					ok->getAggregateOperand());
				if (!cx || !cx->hasOneUse() || cx->getParent() != predBB) {
					allMatch = false;
					break;
				}
				auto *cmpC = llvm::dyn_cast<llvm::ConstantInt>(cx->getCompareOperand());
				auto *newC = llvm::dyn_cast<llvm::ConstantInt>(cx->getNewValOperand());
				if (!cmpC || !newC || !cmpC->getType()->isIntegerTy(8)) {
					allMatch = false;
					break;
				}
				uint64_t expCmp = isLock ? 0 : 1;
				uint64_t expNew = isLock ? 1 : 0;
				if (cmpC->getZExtValue() != expCmp || newC->getZExtValue() != expNew) {
					allMatch = false;
					break;
				}
				llvm::Value *lockArg = CI->getArgOperand(0);
				if (auto *phi = llvm::dyn_cast<llvm::PHINode>(lockArg);
				    phi && phi->getParent() == slowBB)
					lockArg = phi->getIncomingValueForBlock(predBB);
				if (cx->getPointerOperand() != lockArg) {
					allMatch = false;
					break;
				}
				matches.push_back({predBB, cx, ok, lockArg});
			}
			if (!allMatch)
				continue;

			for (auto &m : matches) {
				llvm::IRBuilder<> B(m.cx);
				B.CreateCall(isLock ? plLockFn : plUnlockFn, {m.lockPtr});
				auto *oldBr = m.predBB->getTerminator();
				llvm::BranchInst::Create(contBB, oldBr->getIterator());
				oldBr->eraseFromParent();
				if (m.ok->use_empty())
					m.ok->eraseFromParent();
				if (m.cx->use_empty())
					m.cx->eraseFromParent();
				++loweredPl;
			}
			contBB->removePredecessor(slowBB);
			slowBB->dropAllReferences();
			slowBB->eraseFromParent();
		}
	}

	/* 2. Lower std::sync::poison::mutex::Mutex<T> (4-byte AtomicU32) per type T */
	if (!hasGlobalStdCondvar) {
		const std::string kMutexPrefix = "<std::sync::poison::mutex::Mutex<";
		const std::string kGuardPrefix = "<std::sync::poison::mutex::MutexGuard<";
		const std::string kGuardDropSuffix = " as core::ops::drop::Drop>::drop";
		const std::string kDropGluePrefix = "core::ptr::drop_glue::<std::sync::poison::mutex::MutexGuard<";

		struct TypeGroup {
			std::vector<llvm::Function *> lockFns;
			std::vector<llvm::Function *> dropFns;
			bool unsafe = false;
		};
		std::unordered_map<std::string, TypeGroup> groups;
		for (const auto &ct : condvarMutexTypes)
			groups[ct].unsafe = true;

		for (auto &F : mod) {
			if (F.isDeclaration())
				continue;
			auto dem = stripLtoCloneSuffix(llvm::demangle(F.getName().str()));
			if (dem.starts_with(kMutexPrefix)) {
				if (dem.ends_with(">>::lock")) {
					auto T = dem.substr(kMutexPrefix.size(),
							    dem.size() - kMutexPrefix.size() - 8);
					groups[T].lockFns.push_back(&F);
				} else if (dem.ends_with(">>::try_lock")) {
					auto T = dem.substr(kMutexPrefix.size(),
							    dem.size() - kMutexPrefix.size() - 12);
					groups[T].unsafe = true;
				}
			} else if (dem.starts_with(kGuardPrefix) && dem.ends_with(kGuardDropSuffix)) {
				auto T = dem.substr(kGuardPrefix.size(),
						    dem.size() - kGuardPrefix.size() - kGuardDropSuffix.size() - 1);
				groups[T].dropFns.push_back(&F);
			} else if (dem.starts_with(kDropGluePrefix) && dem.ends_with(">>")) {
				/* If drop_glue inlined futex::Mutex::wake directly, mark unsafe. */
				bool callsWake = false;
				for (auto &I : llvm::instructions(F)) {
					if (auto *CI = llvm::dyn_cast<llvm::CallInst>(&I)) {
						if (auto *callee = CI->getCalledFunction()) {
							auto cdem = stripLtoCloneSuffix(llvm::demangle(callee->getName().str()));
							if (cdem.ends_with("::futex::Mutex>::wake")) {
								callsWake = true;
								break;
							}
						}
					}
				}
				if (callsWake) {
					auto T = dem.substr(kDropGluePrefix.size(),
							    dem.size() - kDropGluePrefix.size() - 2);
					groups[T].unsafe = true;
				}
			}
		}

		auto stdLockFn = getFn("__VERIFIER_mutex_lock", i32Ty);
		auto stdUnlockFn = getFn("__VERIFIER_mutex_unlock", i32Ty);

		for (auto &[T, grp] : groups) {
			if (grp.unsafe || grp.lockFns.empty() || grp.dropFns.empty())
				continue;

			std::vector<StdMutexLockMatch> lockMatches;
			std::vector<StdMutexDropMatch> dropMatches;
			bool ok = true;
			for (auto *LF : grp.lockFns) {
				StdMutexLockMatch m;
				if (!matchStdMutexLock(*LF, m)) {
					ok = false;
					break;
				}
				lockMatches.push_back(m);
			}
			for (auto *DF : grp.dropFns) {
				if (!ok)
					break;
				StdMutexDropMatch m;
				if (!matchStdMutexDrop(*DF, m)) {
					ok = false;
					break;
				}
				dropMatches.push_back(m);
			}
			if (!ok)
				continue;

			for (auto &m : lockMatches) {
				auto *oldTerm = m.fastBB->getTerminator();
				llvm::IRBuilder<> B(oldTerm);
				auto *lockCall = B.CreateCall(stdLockFn, {m.mutexPtr});
				B.CreateBr(m.contBB);
				oldTerm->eraseFromParent();
				if (m.otherSucc != m.contBB)
					m.otherSucc->eraseFromParent();
				m.slowBB->eraseFromParent();

				std::vector<llvm::Instruction *> toErase;
				for (auto &I : *m.fastBB) {
					if (&I == lockCall)
						break;
					toErase.push_back(&I);
				}
				for (auto it = toErase.rbegin(); it != toErase.rend(); ++it) {
					(*it)->dropAllReferences();
					(*it)->eraseFromParent();
				}
				++loweredStd;
			}

			for (auto &m : dropMatches) {
				llvm::IRBuilder<> B(m.xchg);
				B.CreateCall(stdUnlockFn, {m.mutexPtr});

				auto *oldTerm = m.unlockBB->getTerminator();
				llvm::BranchInst::Create(m.doneBB, oldTerm->getIterator());
				oldTerm->eraseFromParent();
				if (m.otherSucc != m.doneBB)
					m.otherSucc->eraseFromParent();
				m.wakeBB->eraseFromParent();

				/* Delete only m.xchg and its transitive users inside unlockBB */
				std::unordered_set<llvm::Instruction *> toDrop = {m.xchg};
				std::vector<llvm::Instruction *> work = {m.xchg};
				while (!work.empty()) {
					auto *cur = work.back();
					work.pop_back();
					for (auto *U : cur->users()) {
						if (auto *UI = llvm::dyn_cast<llvm::Instruction>(U)) {
							if (UI->getParent() == m.unlockBB &&
							    toDrop.insert(UI).second)
								work.push_back(UI);
						}
					}
				}
				bool changed = true;
				while (changed) {
					changed = false;
					for (auto it = toDrop.begin(); it != toDrop.end(); ) {
						if ((*it)->use_empty()) {
							(*it)->eraseFromParent();
							it = toDrop.erase(it);
							changed = true;
						} else {
							++it;
						}
					}
				}
				++loweredStd;
			}
		}
	}

	if (trace && (loweredPl > 0 || loweredStd > 0 || loweredSha > 0)) {
		llvm::errs() << "[transform] lowerRustMutexes: parking_lot=" << loweredPl
			     << " std=" << loweredStd << " sha256=" << loweredSha << "\n";
		llvm::errs().flush();
	}
	return (loweredPl + loweredStd + loweredSha) > 0;
}

} // namespace

auto parseLLVMModule(const std::string &filename, const std::unique_ptr<llvm::LLVMContext> &ctx)
	-> std::unique_ptr<llvm::Module>
{
	llvm::SMDiagnostic err;

	auto mod = llvm::parseIRFile(filename, err, *ctx);
	if (!mod) {
		err.print(filename.c_str(), llvm::dbgs());
		ERROR("Could not parse LLVM IR!\n");
	}
	return std::move(mod);
}

auto cloneModule(const std::unique_ptr<llvm::Module> &mod,
		 const std::unique_ptr<llvm::LLVMContext> &ctx) -> std::unique_ptr<llvm::Module>
{
	/* Roundtrip the module to a stream and then back into the new context */
	std::string str;
	llvm::raw_string_ostream stream(str);

	llvm::WriteBitcodeToFile(*mod, stream);

	llvm::StringRef ref(stream.str());
	std::unique_ptr<llvm::MemoryBuffer> buf(llvm::MemoryBuffer::getMemBuffer(ref));

	return std::move(llvm::parseBitcodeFile(buf->getMemBufferRef(), *ctx).get());
}

void initializeVariableInfo(ModuleInfo &MI, PassModuleInfo &PI)
{
	for (auto &kv : PI.varInfo.globalInfo)
		MI.varInfo.globalInfo[MI.idInfo.VID.at(kv.first)] = kv.second;
	for (auto &kv : PI.varInfo.localInfo) {
		if (MI.idInfo.VID.count(kv.first))
			MI.varInfo.localInfo[MI.idInfo.VID.at(kv.first)] = kv.second;
	}
	MI.varInfo.internalInfo = PI.varInfo.internalInfo;
}

void initializeAnnotationInfo(ModuleInfo &MI, PassModuleInfo &PI)
{
	using Transformer = SExprTransformer<llvm::Value *>;
	Transformer tr;

	for (auto &kv : PI.annotInfo.annotMap) {
		MI.annotInfo.annotMap[MI.idInfo.VID.at(kv.first)] = tr.transform(
			&*kv.second, [&](llvm::Value *v) { return MI.idInfo.VID.at(v); });
	}
}

void initializeFsInfo(ModuleInfo &MI, PassModuleInfo &PI)
{
	MI.fsInfo.filenames.insert(PI.filenames.begin(), PI.filenames.end());
}

void initializeModuleInfo(ModuleInfo &MI, PassModuleInfo &PI)
{
	MI.collectIDs();
	initializeVariableInfo(MI, PI);
	initializeAnnotationInfo(MI, PI);
	initializeFsInfo(MI, PI);
	MI.determinedMM = PI.determinedMM;
}

auto transformLLVMModule(llvm::Module &mod, ModuleInfo &MI,
			 const std::shared_ptr<const Config> &conf) -> bool
{
	PassModuleInfo PI;

	/* NOTE: The order between the analyses, the builder and the managers matters */

	/* First, register the analyses that we are about to use.
	 * We also use an (unused) pass builder to load default analyses */
	llvm::LoopAnalysisManager lam;
	llvm::CGSCCAnalysisManager cgam;
	llvm::FunctionAnalysisManager fam;
	llvm::ModuleAnalysisManager mam;

	mam.registerPass([&] { return MDataInfo(); });
	mam.registerPass([&] { return MMAnalysis(); });
	mam.registerPass([&] { return CallAnalysis(); });
	mam.registerPass([&] { return EscapeAnalysis(); });
	fam.registerPass([&] { return BisimilarityAnalysis(); });
	fam.registerPass([&] { return LoadAnnotationAnalysis(); });

	fam.registerPass([&] { return AAManager(); });
	fam.registerPass([&] { return BasicAA(); });
	fam.registerPass([&] { return TypeBasedAA(); });

	llvm::PassBuilder pb;
	pb.registerModuleAnalyses(mam);
	pb.registerCGSCCAnalyses(cgam);
	pb.registerFunctionAnalyses(fam);
	pb.registerLoopAnalyses(lam);
	pb.crossRegisterProxies(lam, fam, cgam, mam);

	static const bool traceTransform = std::getenv("RUSTMC_TRACE_TRANSFORM") != nullptr;
	auto logPhase = [&](const char *label) {
		if (!traceTransform)
			return;
		size_t defCount = 0;
		for (const auto &F : mod)
			if (!F.isDeclaration())
				++defCount;
		llvm::errs() << "[transform] " << label << " (defined fns=" << defCount << ")\n";
		llvm::errs().flush();
	};
	logPhase("start");

	/* Stub any user-requested void no-op functions before GlobalDCE so
	 * telemetry/logging/metrics sinks don't drag in unreachable runtime graphs. */
	if (!conf->noopFuns.empty()) {
		for (auto &F : mod) {
			if (F.isDeclaration() || !F.getReturnType()->isVoidTy() ||
			    F.hasStructRetAttr() || F.doesNotReturn())
				continue;
			auto demangled = llvm::demangle(F.getName().str());
			bool match = false;
			for (const auto &pat : conf->noopFuns) {
				if (demangled.find(pat) != std::string::npos) {
					match = true;
					break;
				}
			}
			if (!match)
				continue;
			F.deleteBody();
			auto *BB = llvm::BasicBlock::Create(mod.getContext(), "entry", &F);
			llvm::ReturnInst::Create(mod.getContext(), BB);
		}
	}

	/* In --dethv mode, DetHV KVM provides full deterministic Linux syscalls,
	 * virtual clocks, PRNG (getrandom/urandom/RDRAND), VFS, and sockets. Strip
	 * the interpreter's fake OS/nondet stubs from globals_override.ll so the
	 * guest ELF calls real glibc -> DetHV KVM instead of returning zeros. */
	if (conf->dethv) {
		static const char *dethvHostLibcFuns[] = {
			"getrandom",        "dlsym",
			"clock_gettime",    "open64",
			"sched_getaffinity", "sysconf",
			"getenv",           "getpid",
			"getuid",           "getauxval",
			"isatty",           "madvise",
			"pthread_setname_np", "sched_yield",
			"__errno_location",
		};
		for (const char *fnName : dethvHostLibcFuns) {
			if (auto *F = mod.getFunction(fnName)) {
				if (!F->isDeclaration()) {
					F->deleteBody();
					F->setLinkage(llvm::GlobalValue::ExternalLinkage);
				}
			}
		}

		/* globals_override.ll also defines dummy `global i8 0` placeholders
		 * for weak-linked glibc functions (e.g. statx, copy_file_range) so
		 * the legacy interpreter can link. In DetHV, jumping to a `.bss`
		 * global faults on NX; replace them with real extern_weak Function
		 * declarations so glibc resolves them (or NULL -> syscall fallback). */
		static const char *dethvWeakLibcFuns[] = {
			"statx",
			"copy_file_range",
			"pidfd_spawnp",
			"pidfd_getpid",
			"posix_spawn_file_actions_addchdir_np",
		};
		for (const char *fnName : dethvWeakLibcFuns) {
			if (auto *GV = mod.getGlobalVariable(fnName)) {
				llvm::FunctionType *FTy = nullptr;
				for (auto *U : GV->users()) {
					if (auto *CB = llvm::dyn_cast<llvm::CallBase>(U)) {
						if (CB->getCalledOperand() == GV) {
							FTy = CB->getFunctionType();
							break;
						}
					}
				}
				if (!FTy) {
					FTy = llvm::FunctionType::get(
						llvm::Type::getInt32Ty(mod.getContext()), {}, true);
				}
				GV->setName(std::string("__genmc_dead_stub_") + fnName);
				auto *F = llvm::Function::Create(
					FTy, llvm::GlobalValue::ExternalWeakLinkage, fnName, &mod);
				GV->replaceAllUsesWith(F);
				GV->eraseFromParent();
			}
		}

		/* Use glibc's real `environ` populated by DetHV's ELF loader. */
		if (auto *envGV = mod.getGlobalVariable("environ")) {
			if (!envGV->isDeclaration()) {
				envGV->setInitializer(nullptr);
				envGV->setLinkage(llvm::GlobalValue::ExternalLinkage);
			}
		}
	}

	/* Run pre-DCE passes + Internalize + GlobalDCE first */
	{
		llvm::ModulePassManager dceMGR;
		dceMGR.addPass(BypassRustRuntimePass());
		dceMGR.addPass(FixRustAllocLTOPass());
		dceMGR.addPass(RewriteFutexSyscallPass(/*futexOnly=*/conf->dethv));
		dceMGR.addPass(DefineLibcFunsPass(/*keepRealStdio=*/conf->dethv));

		std::unordered_set<std::string> keep;
		if (!conf->programEntryFun.empty())
			keep.insert(conf->programEntryFun);
		for (const auto &entry : conf->programEntryFuns)
			keep.insert(entry);
		keep.insert("__VERIFIER_recovery_routine");
		for (const auto &name : keep) {
			if (auto *F = mod.getFunction(name))
				F->setLinkage(llvm::GlobalValue::ExternalLinkage);
		}
		dceMGR.addPass(llvm::InternalizePass(
			[keep = std::move(keep)](const llvm::GlobalValue &GV) {
				auto name = GV.getName();
				return name.starts_with("__VERIFIER_") ||
				       name.starts_with("llvm.") ||
				       keep.contains(name.str());
			}));
		dceMGR.addPass(llvm::GlobalDCEPass());
		dceMGR.addPass(DeclareInternalsPass());
		dceMGR.run(mod, mam);
	}
	logPhase("after GlobalDCE");

	if (lowerRustMutexes(mod, traceTransform, /*skipCryptoOverrides=*/conf->dethv)) {
		llvm::ModulePassManager postMutexDce;
		postMutexDce.addPass(llvm::GlobalDCEPass());
		postMutexDce.run(mod, mam);
		logPhase("after lowerRustMutexes+GlobalDCE");
	}

	{
		llvm::ModulePassManager inlMGR;
		inlMGR.addPass(llvm::AlwaysInlinerPass());
		inlMGR.addPass(llvm::GlobalDCEPass());
		inlMGR.run(mod, mam);
		logPhase("after AlwaysInlinerPass");
	}

	/*
	 * Phase 1: Run passes up to and including IntrinsicLoweringPass.
	 * IntrinsicLoweringPass converts llvm.memcpy intrinsics to call @memcpy(...)
	 */
	llvm::ModulePassManager preLinkMGR;
	preLinkMGR.addPass(MDataCollectionPass(PI));
	preLinkMGR.run(mod, mam);
	logPhase("after MDataCollectionPass");

	if (conf->inlineFunctions) {
		llvm::ModulePassManager inlMGR;
		inlMGR.addPass(FunctionInlinerPass());
		inlMGR.run(mod, mam);
		logPhase("after FunctionInlinerPass");
	}

	auto runFpm = [&](const char *name, auto pass) {
		llvm::FunctionPassManager fpm;
		fpm.addPass(std::move(pass));
		llvm::ModulePassManager mpm;
		mpm.addPass(llvm::createModuleToFunctionPassAdaptor(std::move(fpm)));
		mpm.run(mod, mam);
		logPhase(name);
	};

	if (!conf->native && !conf->dethv) {
		runFpm("after ExpandReductionsPass", llvm::ExpandReductionsPass());
		{
			ScalarizerPassOptions opts;
			opts.ScalarizeLoadStore = true;
			runFpm("after ScalarizerPass", ScalarizerPass(opts));
		}
		runFpm("after FoldInterpreterUnsupportedConstants",
		       FoldInterpreterUnsupportedConstants());
		runFpm("after PromoteMemcpy", PromoteMemcpy());
		runFpm("after PromoteMemIntrinsicPass", PromoteMemIntrinsicPass());
		runFpm("after PromoteMemMove", PromoteMemMove());
		runFpm("after PromotePause", PromotePause());
		runFpm("after IntrinsicLoweringPass", IntrinsicLoweringPass());
	} else {
		runFpm("after PromotePause", PromotePause());
	}

	/* Verify module after preLinkMGR passes */
	if (llvm::verifyModule(mod, &llvm::errs())) {
		ERROR("Module verification failed after preLinkMGR passes!\n");
	}
	logPhase("after Phase1 verify");

	/*
	 * Phase 2: Continue with remaining passes.
	 * memcpy/memmove/memset remain as declarations (no body) —
	 * they are handled at runtime by ExternalFunctions.cpp handlers.
	 */

	/* Remove strictly write-only non-escaping allocas (primarily rustc's
	 * *.dbg.spill debug-info stack slots) that are never read or passed
	 * anywhere. This is trivially semantics-preserving and eliminates
	 * large numbers of dead MALLOC/Wna/FREE events in every function. */
	{
		for (auto &F : mod) {
			if (F.isDeclaration())
				continue;
			std::vector<llvm::AllocaInst *> deadAllocas;
			for (auto &I : F.getEntryBlock()) {
				auto *AI = llvm::dyn_cast<llvm::AllocaInst>(&I);
				if (!AI)
					continue;
				bool writeOnly = true;
				for (auto *U : AI->users()) {
					auto *SI = llvm::dyn_cast<llvm::StoreInst>(U);
					if (!SI || SI->getPointerOperand() != AI ||
					    SI->getValueOperand() == AI || SI->isVolatile() ||
					    SI->isAtomic()) {
						writeOnly = false;
						break;
					}
				}
				if (writeOnly)
					deadAllocas.push_back(AI);
			}
			for (auto *AI : deadAllocas) {
				std::vector<llvm::StoreInst *> stores;
				for (auto *U : AI->users())
					stores.push_back(llvm::cast<llvm::StoreInst>(U));
				for (auto *SI : stores)
					SI->eraseFromParent();
				AI->eraseFromParent();
			}
		}
	}

	llvm::ModulePassManager basicOptsMGR;

	{
		llvm::FunctionPassManager fpm;
		if (conf->castElimination)
			fpm.addPass(EliminateCastsPass());

		/* SROAPass stays disabled: it can rewrite Rust BTree/Box allocas
		 * into patterns that lose allocation provenance under GenMC. */
		fpm.addPass(PromotePass());
		basicOptsMGR.addPass(llvm::createModuleToFunctionPassAdaptor(std::move(fpm)));
	}

	basicOptsMGR.addPass(DeadArgumentEliminationPass());

	{
		llvm::FunctionPassManager fpm;
		fpm.addPass(LocalSimplifyCFGPass());
		fpm.addPass(EliminateAnnotationsPass());
		fpm.addPass(EliminateRedundantInstPass());
		basicOptsMGR.addPass(llvm::createModuleToFunctionPassAdaptor(std::move(fpm)));
	}

	if (conf->mmDetector)
		basicOptsMGR.addPass(MMDetectorPass(PI));

	auto preserved = basicOptsMGR.run(mod, mam);
	logPhase("after basicOptsMGR");

	llvm::ModulePassManager loopOptsMGR;

	{
		llvm::FunctionPassManager fpm;
		fpm.addPass(EliminateCASPHIsPass());
		fpm.addPass(llvm::JumpThreadingPass());
		fpm.addPass(EliminateUnusedCodePass());
		if (conf->codeCondenser && !conf->checkLiveness)
			fpm.addPass(CodeCondenserPass());
		if (conf->loopJumpThreading)
			fpm.addPass(createFunctionToLoopPassAdaptor(LoopJumpThreadingPass()));

		loopOptsMGR.addPass(llvm::createModuleToFunctionPassAdaptor(std::move(fpm)));
	}
	if (conf->spinAssume)
		loopOptsMGR.addPass(SpinAssumePass(conf->checkLiveness));
	if (conf->unroll.has_value())
		loopOptsMGR.addPass(
			createModuleToFunctionPassAdaptor(createFunctionToLoopPassAdaptor(
				LoopUnrollPass(*conf->unroll, conf->noUnrollFuns))));
	preserved.intersect(loopOptsMGR.run(mod, mam));
	logPhase("after loopOptsMGR");

	/* Run annotation passes last so that the module is stable */
	llvm::ModulePassManager annotMGR;
	{
		llvm::FunctionPassManager fpm;
		if (conf->assumePropagation)
			fpm.addPass(PropagateAssumesPass());
		if (conf->confirmAnnot)
			fpm.addPass(ConfirmationAnnotationPass());
		if (conf->loadAnnot)
			fpm.addPass(LoadAnnotationPass(PI.annotInfo));

		fpm.addPass(InsertUndefs());
		annotMGR.addPass(llvm::createModuleToFunctionPassAdaptor(std::move(fpm)));
	}
	preserved.intersect(annotMGR.run(mod, mam));
	logPhase("after annotMGR");

	initializeModuleInfo(MI, PI);
	assert(!llvm::verifyModule(mod, &llvm::dbgs()));

	return true;
}

void printLLVMModule(llvm::Module &mod, const std::string &out)
{
	auto flags =
#if LLVM_VERSION_MAJOR < 13
		llvm::sys::fs::F_None;
#else
		llvm::sys::fs::OF_None;
#endif
	std::error_code errs;
	auto os = std::make_unique<llvm::raw_fd_ostream>(out.c_str(), errs, flags);

	/* TODO: Do we need an exception? If yes, properly handle it */
	if (errs) {
		WARN("Failed to write transformed module to file " + out + ": " + errs.message());
		return;
	}
	mod.print(*os, nullptr);
}

void writeBitcodeModule(llvm::Module &mod, const std::string &out)
{
	std::error_code errs;
	auto os = std::make_unique<llvm::raw_fd_ostream>(out.c_str(), errs,
							 llvm::sys::fs::OF_None);
	if (errs) {
		WARN("Failed to write bitcode module to file " + out + ": " + errs.message());
		return;
	}
	llvm::WriteBitcodeToFile(mod, *os);
}

void collectModuleInfo(llvm::Module &mod, ModuleInfo &MI)
{
	PassModuleInfo PI;

	llvm::LoopAnalysisManager lam;
	llvm::CGSCCAnalysisManager cgam;
	llvm::FunctionAnalysisManager fam;
	llvm::ModuleAnalysisManager mam;

	mam.registerPass([&] { return MDataInfo(); });

	llvm::PassBuilder pb;
	pb.registerModuleAnalyses(mam);
	pb.registerCGSCCAnalyses(cgam);
	pb.registerFunctionAnalyses(fam);
	pb.registerLoopAnalyses(lam);
	pb.crossRegisterProxies(lam, fam, cgam, mam);

	llvm::ModulePassManager mgr;
	mgr.addPass(MDataCollectionPass(PI));
	mgr.run(mod, mam);

	initializeModuleInfo(MI, PI);
}

} // namespace LLVMModule

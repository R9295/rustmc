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
 */

#include "RustTestDiscovery.hpp"

#include <llvm/Demangle/Demangle.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/Instructions.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/Module.h>
#include <llvm/Support/Regex.h>

#include <algorithm>
#include <set>

using namespace llvm;

static auto stripLegacyRustHash(const std::string &dem) -> std::string
{
	auto pos = dem.rfind("::h");
	if (pos != std::string::npos && pos + 3 < dem.size()) {
		bool allHex = true;
		for (size_t i = pos + 3; i < dem.size(); ++i) {
			char c = dem[i];
			if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) {
				allHex = false;
				break;
			}
		}
		if (allHex && (dem.size() - (pos + 3)) >= 8)
			return dem.substr(0, pos);
	}
	return dem;
}

/* Extract the test function from a single TestDescAndFn struct initializer.
 * The struct contains data fields (byte arrays, string pointers) and exactly
 * one FnOnce::call_once function pointer — the test entry. We find it by
 * scanning the struct's top-level fields for a Function reference. */
static auto extractTestFnFromDescriptor(const Constant *descriptor,
					bool strict = false) -> const Function *
{
	auto *gv = dyn_cast<GlobalVariable>(descriptor);
	if (!gv || !gv->hasInitializer())
		return nullptr;
	if (strict) {
		if (!gv->isConstant())
			return nullptr;
		auto gname = gv->getName();
		if (gname.empty() || gname.starts_with("vtable.") || gname.starts_with("anon.") ||
		    gname.starts_with("alloc_"))
			return nullptr;
	}

	auto *init = gv->getInitializer();
	auto *st = dyn_cast<ConstantAggregate>(init);
	if (!st)
		return nullptr;

	const Function *found = nullptr;
	unsigned fnCount = 0;
	for (unsigned i = 0; i < st->getNumOperands(); ++i) {
		auto *op = st->getOperand(i)->stripPointerCasts();
		if (auto *fn = dyn_cast<Function>(op)) {
			found = fn;
			++fnCount;
		}
	}
	if (!found)
		return nullptr;
	if (strict) {
		if (fnCount != 1)
			return nullptr;
		auto fdem = llvm::demangle(found->getName().str());
		if (fdem.find("FnOnce") == std::string::npos ||
		    fdem.find("call_once") == std::string::npos ||
		    fdem.find("vtable") != std::string::npos)
			return nullptr;
		auto gdem = stripLegacyRustHash(llvm::demangle(gv->getName().str()));
		if (gdem.empty() || fdem.find(gdem) == std::string::npos)
			return nullptr;
	}
	return found;
}

static auto findLangStartUserMain(const Module &mod) -> const Function *
{
	auto *mainFn = mod.getFunction("main");
	if (!mainFn || mainFn->isDeclaration())
		return nullptr;

	const Function *backtraceCandidate = nullptr;
	for (auto &BB : *mainFn) {
		for (auto &I : BB) {
			auto *call = dyn_cast<CallBase>(&I);
			if (!call)
				continue;
			auto *callee = call->getCalledFunction();
			if (!callee)
				continue;
			auto demangled = llvm::demangle(callee->getName().str());
			if (demangled.find("std::rt::lang_start") != std::string::npos &&
			    call->arg_size() >= 1) {
				if (auto *fn = dyn_cast<Function>(
					    call->getArgOperand(0)->stripPointerCasts()))
					return fn;
			}
			/* Under full -O3 + fat LTO, std::rt::lang_start is inlined into
			 * @main and calls __rust_begin_short_backtrace(@crate::main). */
			if (demangled.find("__rust_begin_short_backtrace") != std::string::npos &&
			    call->arg_size() >= 1) {
				if (auto *fn = dyn_cast<Function>(
					    call->getArgOperand(0)->stripPointerCasts())) {
					auto fdem = stripLegacyRustHash(
						llvm::demangle(fn->getName().str()));
					if (fdem.ends_with("::main"))
						return fn;
					if (!backtraceCandidate)
						backtraceCandidate = fn;
				}
			}
		}
	}
	return backtraceCandidate;
}

static auto findTestMainArg(const Function *userMain) -> const Value *
{
	if (!userMain || userMain->isDeclaration())
		return nullptr;

	for (auto &BB : *userMain) {
		for (auto &I : BB) {
			auto *call = dyn_cast<CallBase>(&I);
			if (!call)
				continue;
			auto *callee = call->getCalledFunction();
			if (!callee)
				continue;
			auto demangled = llvm::demangle(callee->getName().str());
			if (demangled.find("test_main_static") == std::string::npos &&
			    demangled.find("test_main_env_args") == std::string::npos)
				continue;
			if (call->arg_size() < 1)
				continue;
			return call->getArgOperand(0)->stripPointerCasts();
		}
	}
	return nullptr;
}

/* Follow the call_once → closure → test chain structurally.
 * When unoptimized, call_once calls {closure#0} which calls the 0-arg test fn.
 * Under full -O3, rustc/LLVM often inlines the test fn directly into call_once
 * (which retains its 1-arg sret parameter); in that case we must NOT jump into
 * an unrelated 0-arg helper called inside the inlined test body. */
static auto resolveTestFunction(const Function *fn, const std::string &descBaseName,
				unsigned depth = 0) -> const Function *
{
	if (!fn || fn->isDeclaration() || depth > 5)
		return fn;
	if (fn->arg_size() == 0)
		return fn;

	SmallVector<const Function *, 4> callees;
	unsigned instCount = 0;
	for (auto &BB : *fn) {
		for (auto &I : BB) {
			++instCount;
			auto *call = dyn_cast<CallBase>(&I);
			if (!call)
				continue;
			auto *callee = call->getCalledFunction();
			if (!callee || callee->isDeclaration() || callee->isIntrinsic())
				continue;
			callees.push_back(callee);
		}
	}

	if (callees.empty())
		return fn;

	/* First, prefer a callee whose demangled name matches the test descriptor
	 * itself (exact match for the test fn, or a nested closure of it). */
	if (!descBaseName.empty()) {
		for (auto *c : callees) {
			auto cdem = stripLegacyRustHash(llvm::demangle(c->getName().str()));
			if (cdem == descBaseName && c->arg_size() == 0)
				return c;
		}
		for (auto *c : callees) {
			auto cdem = stripLegacyRustHash(llvm::demangle(c->getName().str()));
			if (cdem.starts_with(descBaseName + "::{closure") ||
			    cdem.starts_with(descBaseName + "::{{closure"))
				return resolveTestFunction(c, descBaseName, depth + 1);
		}
		/* If this is already a call_once wrapper with an inlined body
		 * (multiple instructions / callees and none is the test fn itself),
		 * execute call_once directly. */
		auto fdem = llvm::demangle(fn->getName().str());
		if (fdem.find("call_once") != std::string::npos)
			return fn;
	}

	/* Legacy fallback for thin wrappers */
	if (instCount <= 20) {
		for (auto *c : callees) {
			if (c->arg_size() == 0)
				return resolveTestFunction(c, descBaseName, depth + 1);
		}
		if (callees.size() == 1)
			return resolveTestFunction(callees[0], descBaseName, depth + 1);
	}

	return fn;
}

static auto discoverViaTestHarness(const Module &mod) -> std::vector<RustTestInfo>
{
	std::vector<RustTestInfo> results;

	auto *userMain = findLangStartUserMain(mod);
	auto *testsArg = findTestMainArg(userMain);

	std::set<std::string> seen;
	auto addEntry = [&](const Constant *entry, bool strict) {
		auto *fn = extractTestFnFromDescriptor(entry, strict);
		if (!fn || fn->isDeclaration())
			return;
		std::string descDemangled;
		std::string descBase;
		if (auto *gv = dyn_cast<GlobalVariable>(entry)) {
			descDemangled = llvm::demangle(gv->getName().str());
			descBase = stripLegacyRustHash(descDemangled);
		}
		auto *resolved = resolveTestFunction(fn, descBase);
		if (!resolved || resolved->isDeclaration())
			return;
		auto name = resolved->getName().str();
		if (!seen.insert(name).second)
			return;
		auto resolvedDemangled = llvm::demangle(name);
		/* If -O3 inlined the test body into call_once, preserve the clean
		 * descriptor name (e.g. crate::tests::foo) for filtering & traces. */
		std::string displayName =
			(!descDemangled.empty() &&
			 resolvedDemangled.find("call_once") != std::string::npos)
				? descDemangled
				: resolvedDemangled;
		results.push_back({name, std::move(displayName)});
	};

	auto scanGlobalArray = [&](const GlobalVariable *arrGV, bool strict) {
		if (!arrGV || !arrGV->hasInitializer())
			return;
		auto *arr = arrGV->getInitializer();
		if (auto *arrStruct = dyn_cast<ConstantAggregate>(arr)) {
			for (unsigned i = 0; i < arrStruct->getNumOperands(); ++i)
				addEntry(arrStruct->getOperand(i)->stripPointerCasts(), strict);
		} else {
			addEntry(arr->stripPointerCasts(), strict);
		}
	};

	if (testsArg) {
		if (auto *testsGV = dyn_cast<GlobalVariable>(testsArg)) {
			scanGlobalArray(testsGV, false);
		} else if (auto *testsAlloca = dyn_cast<AllocaInst>(testsArg)) {
			for (auto &BB : *userMain) {
				for (auto &I : BB) {
					if (auto *store = dyn_cast<StoreInst>(&I)) {
						if (store->getPointerOperand()
							    ->stripInBoundsOffsets() != testsAlloca)
							continue;
						if (auto *entry = dyn_cast<Constant>(
							    store->getValueOperand()
								    ->stripPointerCasts()))
							addEntry(entry, false);
					} else if (auto *mc = dyn_cast<MemCpyInst>(&I)) {
						if (mc->getRawDest()->stripInBoundsOffsets() !=
						    testsAlloca)
							continue;
						if (auto *srcGV = dyn_cast<GlobalVariable>(
							    mc->getRawSource()
								    ->stripPointerCasts()))
							scanGlobalArray(srcGV, false);
					}
				}
			}
		}
	}

	/* Fallback for full -O3 + fat LTO where test_main_env_args_abort /
	 * test_main_static was inlined into userMain (or main). Scan the function
	 * for references to TestDescAndFn constant globals. */
	if (results.empty()) {
		auto scanFnForDescriptors = [&](const Function *F) {
			if (!F || F->isDeclaration())
				return;
			for (auto &BB : *F) {
				for (auto &I : BB) {
					for (const Use &U : I.operands()) {
						auto *op = U.get()->stripPointerCasts();
						auto *gv = dyn_cast<GlobalVariable>(op);
						if (!gv)
							continue;
						addEntry(gv, true);
						if (gv->isConstant() && gv->hasInitializer() &&
						    isa<ConstantAggregate>(gv->getInitializer()))
							scanGlobalArray(gv, true);
					}
				}
			}
		};
		scanFnForDescriptors(userMain);
		if (results.empty())
			scanFnForDescriptors(mod.getFunction("main"));
	}

	std::sort(results.begin(), results.end(),
		  [](const RustTestInfo &a, const RustTestInfo &b) {
			  return a.demangledName < b.demangledName;
		  });
	return results;
}

static auto applyFilter(std::vector<RustTestInfo> tests, const std::string &filter)
	-> std::vector<RustTestInfo>
{
	if (filter.empty())
		return tests;

	std::vector<RustTestInfo> filtered;
	for (auto &t : tests) {
		if (t.demangledName.find(filter) != std::string::npos)
			filtered.push_back(std::move(t));
	}
	return filtered;
}

auto discoverRustTests(const Module &mod, const std::string &filter) -> std::vector<RustTestInfo>
{
	auto tests = discoverViaTestHarness(mod);
	return applyFilter(std::move(tests), filter);
}

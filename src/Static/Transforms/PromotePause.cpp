#include "PromotePause.hpp"

#include "../../Error.hpp"
#include <llvm/ADT/Twine.h>
#include <llvm/Analysis/InstructionSimplify.h>
#include <llvm/IR/BasicBlock.h>
#include <llvm/IR/DebugInfo.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/InstIterator.h>
#include <llvm/IR/InstrTypes.h>
#include <llvm/IR/Instruction.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/PassManager.h>
#include <llvm/IR/Type.h>

#include <ranges>

using namespace llvm;

void removePromotedPauses(std::ranges::input_range auto &&promoted)
{
	for (auto *CI : promoted) {
		//errs() << "Erasing: ";
		//CI->dump();

		if (!CI->use_empty()) {
			// Replace uses with undef of matching type
			//errs() << "Use list not empty";
		} else {
			//errs() << "No uses";

			if (auto *V = dyn_cast<Value>(CI)) {
				if (V->hasNUses(0)) {
					//errs() << "No uses, erasing";
					CI->eraseFromParent();
				} else {
					//errs() << "Has uses, not erasing";
				}
			} else {
				//errs() << "Not a value, cannot erase";
			}
		}

	}
}

auto PromotePause::run(Function &F, FunctionAnalysisManager &FAM) -> PreservedAnalyses
{
	int promotecount = 0;
	int potentialpromote = 0;
	auto modified = false;
	int gep_edge_cases = 0;

	SmallVector<llvm::CallInst *, 8> promoted;

	for (auto &I : instructions(F)) {

		if (auto *CI = dyn_cast<CallInst>(&I)){
			if (CI->getCalledFunction()) {
				if (CI->getCalledFunction()->getName() == "llvm.x86.sse2.pause" || CI->getCalledFunction()->getName() == "llvm.x86.avx.vzeroupper" ){
					/* If this pause sits inside a bounded spin-wait countdown loop
					 * (e.g. Rust's std::sys::sync::mutex::futex::Mutex::lock_contended
					 * spinning 100 times before futex_wait), clamp the initial spin count
					 * to 1 so GenMC doesn't explore 100 redundant spin interleavings while
					 * keeping all non-spin loops completely untouched. */
					if (CI->getCalledFunction()->getName() == "llvm.x86.sse2.pause") {
						BasicBlock *BB = CI->getParent();
						for (auto &phi : BB->phis()) {
							if (!phi.getType()->isIntegerTy())
								continue;
							bool hasSelfDec = false;
							for (unsigned k = 0; k < phi.getNumIncomingValues(); ++k) {
								if (phi.getIncomingBlock(k) != BB)
									continue;
								if (auto *BO = dyn_cast<BinaryOperator>(phi.getIncomingValue(k))) {
									if (BO->getOpcode() == Instruction::Add &&
									    BO->getOperand(0) == &phi) {
										if (auto *C = dyn_cast<ConstantInt>(BO->getOperand(1))) {
											if (C->isMinusOne())
												hasSelfDec = true;
										}
									} else if (BO->getOpcode() == Instruction::Sub &&
										   BO->getOperand(0) == &phi) {
										if (auto *C = dyn_cast<ConstantInt>(BO->getOperand(1))) {
											if (C->isOne())
												hasSelfDec = true;
										}
									}
								}
							}
							if (hasSelfDec) {
								for (unsigned k = 0; k < phi.getNumIncomingValues(); ++k) {
									if (phi.getIncomingBlock(k) == BB)
										continue;
									if (auto *C = dyn_cast<ConstantInt>(phi.getIncomingValue(k))) {
										if (C->getSExtValue() > 1) {
											phi.setIncomingValue(
												k, ConstantInt::get(phi.getType(), 1));
											modified = true;
										}
									}
								}
							}
						}
					}
					promoted.push_back(CI);
					modified = true;
				}
			} else {
				//errs() << "Unknown function\n";
			}
		}
		
	}

	removePromotedPauses(promoted);
	return modified ? PreservedAnalyses::none() : PreservedAnalyses::all();
}

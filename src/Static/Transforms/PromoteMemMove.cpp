#include "PromoteMemMove.hpp"

#include "../../Error.hpp"
#include <algorithm>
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

void removePromoted3(std::ranges::input_range auto &&promoted)
{
	for (auto *MI : promoted) {
		BitCastInst *dst = dyn_cast<BitCastInst>(MI->getRawDest());
		BitCastInst *src = nullptr;
		if (auto *MC = dyn_cast<MemMoveInst>(MI))
			src = dyn_cast<BitCastInst>(MC->getRawSource());

		MI->eraseFromParent();
		if (dst && dst->hasNUses(0))
			dst->eraseFromParent();
		if (src && src->hasNUses(0))
			src->eraseFromParent();
	}
}

bool promoteMemMove(MemMoveInst *MI, SmallVector<llvm::MemIntrinsic *, 8> &promoted, uint64_t length)
{
	/* Leave large constant memmoves to IntrinsicLoweringPass / FN_Memmove. */
	if (length > 256)
		return false;

	if (length == 0) {
		promoted.push_back(MI);
		return true;
	}

	IRBuilder<> builder(MI);
	LLVMContext &ctx = MI->getContext();
	Type *I64Type = Type::getInt64Ty(ctx);
	Type *I8Type = Type::getInt8Ty(ctx);

	uint64_t srcAlign = MI->getSourceAlign().valueOrOne().value();
	uint64_t dstAlign = MI->getDestAlign().valueOrOne().value();
	uint64_t align = std::min(srcAlign, dstAlign);
	uint64_t step = align >= 8 ? 8 : (align >= 4 ? 4 : (align >= 2 ? 2 : 1));
	Type *StepTy = IntegerType::get(ctx, step * 8);

	/* Load the entire source range before issuing any stores so overlapping
	 * src/dst ranges preserve exact memmove semantics, and never access
	 * beyond `length` bytes. */
	SmallVector<std::pair<uint64_t, Value *>, 32> loaded;
	uint64_t i = 0;
	for (; i + step <= length; i += step) {
		Value *offset = ConstantInt::get(I64Type, i);
		Value *gepSrc = builder.CreateInBoundsGEP(I8Type, MI->getSource(), offset, "memmove.src");
		Value *val = builder.CreateLoad(StepTy, gepSrc, "memmove.load");
		loaded.emplace_back(i, val);
	}
	for (; i < length; ++i) {
		Value *offset = ConstantInt::get(I64Type, i);
		Value *gepSrc = builder.CreateInBoundsGEP(I8Type, MI->getSource(), offset, "memmove.src");
		Value *val = builder.CreateLoad(I8Type, gepSrc, "memmove.load");
		loaded.emplace_back(i, val);
	}

	for (const auto &[off, val] : loaded) {
		Value *offset = ConstantInt::get(I64Type, off);
		Value *gepDst = builder.CreateInBoundsGEP(I8Type, MI->getDest(), offset, "memmove.dst");
		builder.CreateStore(val, gepDst);
	}

	promoted.push_back(MI);
	return true;
}

auto PromoteMemMove::run(Function &F, FunctionAnalysisManager &FAM) -> PreservedAnalyses
{
	auto modified = false;
	SmallVector<llvm::MemIntrinsic *, 8> promoted;

	for (auto &I : instructions(F)) {
		if (auto *MI = dyn_cast<MemMoveInst>(&I)) {
			if (auto *constLength = dyn_cast<ConstantInt>(MI->getLength())) {
				if (promoteMemMove(MI, promoted, constLength->getZExtValue()))
					modified = true;
			}
		}
	}
	removePromoted3(promoted);
	return modified ? PreservedAnalyses::none() : PreservedAnalyses::all();
}

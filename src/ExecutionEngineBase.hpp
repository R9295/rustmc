/*
 * GenMC -- Generic Model Checking.
 *
 * Abstract execution engine interface decoupling GenMCDriver from
 * the execution backend (LLVM IR Interpreter vs. Native JIT + Fiber runtime).
 */

#ifndef __EXECUTION_ENGINE_BASE_HPP__
#define __EXECUTION_ENGINE_BASE_HPP__

#include "ASize.hpp"
#include "MemAccess.hpp"
#include "Static/ModuleID.hpp"
#include "SAddr.hpp"
#include "SExpr.hpp"
#include "SVal.hpp"
#include "ThreadInfo.hpp"
#include "VectorClock.hpp"

#include <llvm/IR/Instructions.h>
#include <llvm/Support/raw_ostream.h>

#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace llvm {

/* Pers: The state of the program -- i.e., part of the program being executed */
enum class ProgramState {
	Ctors,
	Main,
	Dtors,
	Recovery
};

/* The state of the current execution */
enum class ExecutionState {
	Normal,
	Replay
};

} /* namespace llvm */

struct SavedEEState {
	virtual ~SavedEEState() = default;
};

class ExecutionEngineBase {
public:
	using AnnotID = ModuleID::ID;
	using AnnotT = SExpr<AnnotID>;

	virtual ~ExecutionEngineBase() = default;

	/*** Execution lifecycle ***/
	virtual void reset() = 0;
	virtual void resetThread(unsigned int id) = 0;
	virtual void prepareThreadForExecution(unsigned int id) = 0;
	virtual int runAsMain(const std::string &mainFunName) = 0;
	virtual void runRecovery() = 0;
	virtual void setExecutionContext(const std::vector<ThreadInfo> &tis) = 0;

	/*** Thread management & scheduling ***/
	virtual void scheduleThread(int tid) = 0;
	virtual void addThreadFromInfo(const ThreadInfo &ti) = 0;
	virtual void addRecoveryThread(int tid) = 0;
	virtual void setupRecoveryRoutine(int tid) = 0;
	virtual void cleanupRecoveryRoutine(int tid) = 0;

	virtual unsigned int getNumThreads() const = 0;
	virtual bool isThreadAlive(int tid) const = 0;
	virtual bool isCurThreadBlocked() const = 0;
	virtual unsigned int getThreadGlobalInsts(int tid) const = 0;
	virtual bool isNextThreadInstLoad(int tid) const = 0;
	virtual std::string getThreadLabel(int tid) const = 0;
	virtual std::string getThreadFunName(int tid) const = 0;
	virtual std::pair<int, std::string> getThreadPrefixLOC(int tid,
							       unsigned int idx) const = 0;
	virtual void printCurCallStack(llvm::raw_ostream &os) const = 0;

	/*** State, static memory & RMW helpers ***/
	virtual llvm::ProgramState getProgramState() const = 0;
	virtual llvm::ExecutionState getExecState() const = 0;
	virtual SVal getLocInitVal(const AAccess &access) = 0;
	virtual bool isStaticallyAllocated(SAddr addr) const = 0;
	virtual std::string getStaticName(SAddr addr) const = 0;
	virtual std::unique_ptr<AnnotT> getCurrentAnnotConcretized() = 0;

	/*** Error trace replay ***/
	virtual std::unique_ptr<SavedEEState> saveEEState() = 0;
	virtual void restoreEEState(std::unique_ptr<SavedEEState> s) = 0;
	virtual void replayExecutionBefore(const VectorClock &before) = 0;

	/*** Pure atomic RMW helper (shared across all backends) ***/
	static SVal computeAtomicRMWOperation(SVal oldVal, SVal val, ASize size,
					      llvm::AtomicRMWInst::BinOp op)
	{
		switch (op) {
		case llvm::AtomicRMWInst::Xchg:
			return val;
		case llvm::AtomicRMWInst::Add:
			return oldVal + val;
		case llvm::AtomicRMWInst::Sub:
			return oldVal - val;
		case llvm::AtomicRMWInst::And:
			return oldVal & val;
		case llvm::AtomicRMWInst::Nand:
			return ~(oldVal & val);
		case llvm::AtomicRMWInst::Or:
			return oldVal | val;
		case llvm::AtomicRMWInst::Xor:
			return oldVal ^ val;
		case llvm::AtomicRMWInst::Max:
			return SVal(oldVal).signExtendBottom(size.getBits())
					       .sgt(SVal(val).signExtendBottom(size.getBits()))
				       ? oldVal
				       : val;
		case llvm::AtomicRMWInst::Min:
			return SVal(oldVal).signExtendBottom(size.getBits())
					       .slt(SVal(val).signExtendBottom(size.getBits()))
				       ? oldVal
				       : val;
		case llvm::AtomicRMWInst::UMax:
			return oldVal.ugt(val) ? oldVal : val;
		case llvm::AtomicRMWInst::UMin:
			return oldVal.ult(val) ? oldVal : val;
		default:
			return val;
		}
	}
};

#endif /* __EXECUTION_ENGINE_BASE_HPP__ */

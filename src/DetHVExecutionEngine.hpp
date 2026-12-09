/*
 * RustMC / GenMC -- DetHV KVM Hypervisor-Driven Execution Engine.
 *
 * Compiles the NativeInstrumentPass-transformed LLVM module once into a real
 * x86_64 Linux ELF linked with DetHVGuestRuntime.o, boots it inside DetHV KVM
 * (libdethv.a), snapshots right before test entry, and drives GenMC model
 * checking via hypercalls + microsecond hardware PTE_D snapshot restores.
 */

#ifndef __DETHV_EXECUTION_ENGINE_HPP__
#define __DETHV_EXECUTION_ENGINE_HPP__

#include "DetHVProtocol.h"
#include "ExecutionEngineBase.hpp"
#include "Static/Transforms/NativeInstrumentPass.hpp"

#include <dethv.h>

#include <llvm/IR/Module.h>
#include <sys/types.h>

#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

class GenMCDriver;
class Config;
class SAddrAllocator;
struct ModuleInfo;

struct DetHVStaticGlobalInfo {
	uintptr_t start = 0;
	uintptr_t end = 0;
	std::string name;
	std::vector<uint8_t> initBytes;
	bool isConst = false;
	bool isInternal = false;
};

struct DetHVThread {
	int id = 0;
	int parentId = -1;
	uint64_t startFn = 0;
	uint64_t arg = 0;
	std::string funName;
	bool alive = false;
	bool blocked = false;
	bool atLoad = false;
	bool needsGuestInit = false;
	bool inBarrierWait = false;
	unsigned int globalInstructions = 0;
	std::vector<uint32_t> eventLocIds;
	std::vector<SAddr> allocaStack;
	dethv_det_ctx_t detCtx{};
	dethv_det_ctx_t initDetCtx{};

	using MyRNG = std::minstd_rand;
	static constexpr unsigned int seed = 1995;
	MyRNG rng{seed};
};

/* Compiled DetHV guest ELF artifact, compiled ONCE and reused across all
 * discovered tests (including forked per-test children via shared elfPath). */
struct DetHVCompiledModule {
	std::string elfPath;
	pid_t ownerPid = 0;
	NativeInstrumentMeta meta;

	/* Cached live KVM VM + base snapshot for in-process multi-test reuse
	 * (recreated automatically if accessed from a forked child PID). */
	dethv_vm_t *cachedVm = nullptr;
	dethv_snapshot_t *cachedBaseSnap = nullptr;
	pid_t cachedVmPid = 0;
	GenMCGuestInitInfo cachedGuestInfo{};
	std::vector<DetHVStaticGlobalInfo> cachedStaticGlobals;
	std::unordered_map<uint64_t, std::string> cachedFuncPtrToName;
	dethv_det_ctx_t cachedBaseDetCtx{};

	~DetHVCompiledModule();

	static std::shared_ptr<DetHVCompiledModule>
	compile(std::unique_ptr<llvm::Module> M, std::unique_ptr<llvm::LLVMContext> Ctx,
		const std::vector<std::string> &entryFuns,
		const std::vector<std::string> &noopThreads = {});
};

class DetHVExecutionEngine : public ExecutionEngineBase {
public:
	DetHVExecutionEngine(std::unique_ptr<llvm::Module> M, std::unique_ptr<ModuleInfo> MI,
			     GenMCDriver *driver, const Config *userConf,
			     SAddrAllocator &alloctor);
	~DetHVExecutionEngine() override;

	static std::unique_ptr<DetHVExecutionEngine> create(std::unique_ptr<llvm::Module> M,
							    std::unique_ptr<ModuleInfo> MI,
							    GenMCDriver *driver,
							    const Config *userConf,
							    SAddrAllocator &alloctor);

	static void setPrebuiltModule(std::shared_ptr<DetHVCompiledModule> mod);
	static std::shared_ptr<DetHVCompiledModule> getPrebuiltModule();

	/*** ExecutionEngineBase interface ***/
	void reset() override;
	void resetThread(unsigned int id) override;
	void prepareThreadForExecution(unsigned int id) override;
	void setExecutionContext(const std::vector<ThreadInfo> &tis) override;
	int runAsMain(const std::string &mainFunName) override;
	void scheduleThread(int tid) override;
	void addThreadFromInfo(const ThreadInfo &ti) override;
	void addRecoveryThread(int tid) override;
	void setupRecoveryRoutine(int tid) override;
	void cleanupRecoveryRoutine(int tid) override;
	void runRecovery() override;

	unsigned int getNumThreads() const override { return threads.size(); }
	bool isThreadAlive(int tid) const override;
	bool isCurThreadBlocked() const override;
	unsigned int getThreadGlobalInsts(int tid) const override;
	bool isNextThreadInstLoad(int tid) const override;
	std::string getThreadLabel(int tid) const override;
	std::string getThreadFunName(int tid) const override;
	std::pair<int, std::string> getThreadPrefixLOC(int tid,
						       unsigned int idx) const override;
	void printCurCallStack(llvm::raw_ostream &os) const override;

	llvm::ProgramState getProgramState() const override { return programState; }
	llvm::ExecutionState getExecState() const override { return execState; }
	SVal getLocInitVal(const AAccess &access) override;
	bool isStaticallyAllocated(SAddr addr) const override;
	std::string getStaticName(SAddr addr) const override;
	std::unique_ptr<AnnotT> getCurrentAnnotConcretized() override { return nullptr; }

	std::unique_ptr<SavedEEState> saveEEState() override;
	void restoreEEState(std::unique_ptr<SavedEEState> s) override;
	void replayExecutionBefore(const VectorClock &before) override;

	/* DetHV C callbacks */
	bool handleHypercall(dethv_vm_t *vm, uint64_t nr, uint64_t a1, uint64_t a2, uint64_t a3,
			     uint64_t a4, uint64_t a5, uint64_t a6, uint64_t *raxOut,
			     bool *stopVm);
	void handleSyscallMemRead(dethv_vm_t *vm, uint64_t guestVaddr, void *data, size_t len);
	void handleSyscallMemWrite(dethv_vm_t *vm, uint64_t guestVaddr, const void *data,
				   size_t len);

private:
	GenMCDriver *driver = nullptr;
	const Config *userConf = nullptr;
	std::unique_ptr<ModuleInfo> MI;
	std::shared_ptr<DetHVCompiledModule> compiled;

	uint32_t testIdx = 0;

	/* Live KVM VM + base snapshot (owned by compiled cache or local) */
	dethv_vm_t *vm = nullptr;
	dethv_snapshot_t *baseSnap = nullptr;
	GenMCGuestInitInfo guestInfo{};
	dethv_det_ctx_t baseDetCtx{};
	bool initReceived = false;

	std::vector<DetHVStaticGlobalInfo> staticGlobals;
	std::unordered_map<uint64_t, std::string> funcPtrToName;
	std::unordered_map<uint64_t, unsigned int> funcPtrToId;
	std::vector<uint64_t> idToFuncPtr;

	/* Active heap sizes (for libc realloc support) */
	std::unordered_map<uint64_t, uint64_t> activeHeapSizes;

	/* Thread state */
	std::vector<DetHVThread> threads;
	int curTid = 0;
	int scheduledTid = 0;
	llvm::ProgramState programState = llvm::ProgramState::Main;
	llvm::ExecutionState execState = llvm::ExecutionState::Normal;

	void ensureVmReady();
	void loadGuestDescriptorTables();

	Event currPos() const { return Event(curTid, threads[curTid].globalInstructions); }
	Event incPos(uint32_t locId);
	void decPos();

	bool isHeapAddr(uint64_t p) const
	{
		return p >= guestInfo.heap_base && p < guestInfo.heap_base + guestInfo.heap_size;
	}
	bool isAutoAddr(uint64_t p) const
	{
		return p >= guestInfo.auto_base && p < guestInfo.auto_base + guestInfo.auto_size;
	}
	bool isTlsAddr(uint64_t p) const
	{
		return p >= guestInfo.tls_arena_base &&
		       p < guestInfo.tls_arena_base + guestInfo.tls_arena_size;
	}
	bool isFiberStackAddr(uint64_t p) const
	{
		return (p >= guestInfo.stack_arena_base &&
			p < guestInfo.stack_arena_base + guestInfo.stack_arena_size) ||
		       (p >= guestInfo.main_stack_lo && p < guestInfo.main_stack_hi);
	}

	const DetHVStaticGlobalInfo *findStaticGlobal(uint64_t p, size_t *outIdx = nullptr) const;
	bool isTrackedSharedAddr(uint64_t p) const;
	SAddr ptrToSAddr(uint64_t ptr, bool *isStaticOut = nullptr,
			 size_t *staticIdxOut = nullptr) const;
	uint64_t saddrToPtr(SAddr addr) const;

	void mirrorGuestWrite(uint64_t guestPtr, uint64_t val, uint32_t size, bool isMutableStatic);
	void writeMailboxSwitch(uint32_t action, int targetTid, uint64_t retVal, uint8_t retOk);
	void writeMailboxOkOnly(uint8_t retOk);
	bool maybeSwitchAfterEvent(uint64_t retVal, uint8_t retOk, bool *stopVm);

	/* Individual hypercall handlers */
	uint64_t hcLoad(uint64_t ptr, uint32_t size, int ordInt, int atypeInt, uint32_t locId,
			bool allowUninit, bool *stopVm);
	uint64_t hcStore(uint64_t ptr, uint64_t val, uint32_t size, int ordInt, int atypeInt,
			 uint32_t locId, bool *stopVm);
	uint64_t hcCmpXchg(uint64_t reqVaddr, bool *stopVm);
	uint64_t hcAtomicRMW(uint64_t reqVaddr, bool *stopVm);
	uint64_t hcFence(int ordInt, uint32_t locId, bool *stopVm);
	uint64_t hcAlloca(uint64_t size, uint64_t align, uint32_t locId, bool *stopVm);
	uint64_t hcFrameExit(uint64_t mark, bool *stopVm);
	uint64_t hcMalloc(uint64_t size, uint64_t align, bool *stopVm);
	uint64_t hcFree(uint64_t ptr, bool *stopVm);
	uint64_t hcThreadCreate(uint64_t attr, uint64_t startFn, uint64_t arg, int32_t symm,
				bool *stopVm);
	uint64_t hcThreadJoin(int64_t tidRaw, bool *stopVm);
	uint64_t hcThreadFinish(uint64_t retVal, bool *stopVm);
	uint64_t hcMutexLock(uint64_t lockPtr, uint32_t byteSize, bool *stopVm);
	uint64_t hcMutexUnlock(uint64_t lockPtr, uint32_t byteSize, bool *stopVm);
	uint64_t hcMutexTrylock(uint64_t lockPtr, uint32_t byteSize, bool *stopVm);
	uint64_t hcMutexDestroy(uint64_t lockPtr, bool *stopVm);
	uint64_t hcBarrierInit(uint64_t barPtr, uint32_t count, bool *stopVm);
	uint64_t hcBarrierWait(uint64_t barPtr, bool *stopVm);
	uint64_t hcBarrierDestroy(uint64_t barPtr, bool *stopVm);
};

#endif /* __DETHV_EXECUTION_ENGINE_HPP__ */

/*
 * RustMC / GenMC -- Native Execution Engine (LLVM ORC JIT + Cooperative Fibers).
 */

#ifndef __NATIVE_EXECUTION_ENGINE_HPP__
#define __NATIVE_EXECUTION_ENGINE_HPP__

#include "Config.hpp"
#include "ExecutionEngineBase.hpp"
#include "SAddrAllocator.hpp"
#include "Static/ModuleInfo.hpp"
#include "Static/Transforms/NativeInstrumentPass.hpp"

#include <llvm/ExecutionEngine/Orc/LLJIT.h>
#include <llvm/IR/Module.h>

#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

class GenMCDriver;

struct FiberContext {
	void *rsp = nullptr;
	void *rbx = nullptr;
	void *rbp = nullptr;
	void *r12 = nullptr;
	void *r13 = nullptr;
	void *r14 = nullptr;
	void *r15 = nullptr;
	uint32_t mxcsr = 0x1f80;
	uint16_t fcw = 0x037f;
	uint16_t pad = 0;
};

struct NativeThread {
	using MyRNG = std::minstd_rand;
	static constexpr int seed = 1995;

	int id = 0;
	int parentId = -1;
	void *startFn = nullptr;
	void *arg = nullptr;
	std::string funName;

	FiberContext ctx{};
	void *stackBase = nullptr;
	size_t stackSize = 0;

	bool alive = false;
	bool blocked = false;
	bool atLoad = false;
	unsigned int globalInstructions = 0;
	unsigned int noopThreadDepth = 0;
	MyRNG rng{seed};

	/* Escaping stack allocas (SAddr) allocated in active frames of this thread */
	std::vector<SAddr> allocaStack;

	/* Recorded debug locId per event index (1-based) */
	std::vector<uint32_t> eventLocIds;
};

struct StaticGlobalInfo {
	uintptr_t start = 0;
	uintptr_t end = 0;
	std::string name;
	bool isConst = false;
	bool isInternal = false;
	bool dirty = false;
	std::vector<uint8_t> initBytes;
};

struct NativeCompiledModule {
	using EntryWrapperFn = void (*)();

	std::unique_ptr<llvm::orc::LLJIT> jit;
	NativeInstrumentMeta meta;
	std::unordered_map<std::string, EntryWrapperFn> entryWrappers;
	std::vector<StaticGlobalInfo> staticGlobals;
	std::vector<uint8_t> tlsInitTemplate;
	size_t tlsStride = 0;
	std::unordered_map<void *, std::string> funcPtrToName;

	static std::shared_ptr<NativeCompiledModule>
	compile(std::unique_ptr<llvm::Module> M, std::unique_ptr<llvm::LLVMContext> Ctx,
		const std::vector<std::string> &entryFuns,
		const std::vector<std::string> &noopThreads = {});
};

class NativeExecutionEngine : public ExecutionEngineBase {
public:
	static void setPrebuiltModule(std::shared_ptr<NativeCompiledModule> mod);
	static std::shared_ptr<NativeCompiledModule> getPrebuiltModule();

	static std::unique_ptr<NativeExecutionEngine>
	create(std::unique_ptr<llvm::Module> M, std::unique_ptr<ModuleInfo> MI,
	       GenMCDriver *driver, const Config *userConf, SAddrAllocator &alloctor);

	NativeExecutionEngine(std::unique_ptr<llvm::Module> M, std::unique_ptr<ModuleInfo> MI,
			      GenMCDriver *driver, const Config *userConf,
			      SAddrAllocator &alloctor);
	~NativeExecutionEngine() override;

	/*** ExecutionEngineBase overrides ***/
	void reset() override;
	void resetThread(unsigned int id) override;
	void prepareThreadForExecution(unsigned int id) override;
	int runAsMain(const std::string &mainFunName) override;
	void runRecovery() override;
	void setExecutionContext(const std::vector<ThreadInfo> &tis) override;

	void scheduleThread(int tid) override;
	void addThreadFromInfo(const ThreadInfo &ti) override;
	void addRecoveryThread(int tid) override;
	void setupRecoveryRoutine(int tid) override;
	void cleanupRecoveryRoutine(int tid) override;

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

	/*** Runtime entrypoints invoked by JIT-compiled code ***/
	void fiberEntry();

	uint64_t rtLoad(void *ptr, uint32_t size, int ord, int atype, uint32_t locId,
			bool allowUninit = false);
	void rtLoadBytes(void *ptr, void *outBuf, uint64_t size, int ord, uint32_t locId,
			 bool allowUninit = false);
	void rtStore(void *ptr, uint64_t val, uint32_t size, int ord, int atype, uint32_t locId);
	void rtStoreBytes(void *ptr, const void *inBuf, uint64_t size, int ord, uint32_t locId);
	uint64_t rtCmpXchg(void *ptr, uint64_t cmpVal, uint64_t newVal, uint32_t size,
			   int succOrd, int failOrd, int atype, uint8_t *okOut, uint32_t locId);
	uint64_t rtAtomicRMW(void *ptr, uint64_t val, uint32_t size, int op, int ord, int atype,
			     uint32_t locId, uint32_t wattr);
	void rtNoopThreadEnter();
	void rtNoopThreadExit();
	void rtFence(int ord, uint32_t locId);
	void *rtMemcpy(void *dst, const void *src, uint64_t len, uint32_t locId);
	void *rtMemmove(void *dst, const void *src, uint64_t len, uint32_t locId);
	void *rtMemset(void *dst, uint8_t val, uint64_t len, uint32_t locId);

	uint64_t rtFrameEnter();
	void rtFrameExit(uint64_t mark);
	void *rtAlloca(uint64_t size, uint64_t align, uint32_t locId);
	void *rtTlsAddr(uint64_t offset);

	void rtRustPanic();
	void rtAbort();

	/* __VERIFIER_* & allocator runtime handlers */
	void *rtMalloc(uint64_t size, uint64_t align, bool zeroed);
	void *rtRealloc(void *ptr, uint64_t newSize);
	void *rtRustRealloc(void *ptr, uint64_t oldSize, uint64_t align, uint64_t newSize);
	void rtFree(void *ptr);
	int32_t rtThreadCreate(void *attr, void *startFn, void *arg, int32_t symm);
	void *rtThreadJoin(int64_t tid);
	void rtThreadExit(void *retval);
	int32_t rtThreadSelf();
	int32_t rtAtExit(void *fn);
	int32_t rtMutexInit(void *lock, void *attr);
	int32_t rtMutexLock(void *lock, uint32_t byteSize);
	int32_t rtMutexUnlock(void *lock, uint32_t byteSize);
	int32_t rtMutexTrylock(void *lock, uint32_t byteSize);
	int32_t rtMutexDestroy(void *lock);
	int32_t rtBarrierInit(void *barrier, void *attr, uint32_t count);
	int32_t rtBarrierWait(void *barrier);
	int32_t rtBarrierDestroy(void *barrier);
	void rtAssume(int32_t cond);
	void rtAssertFail(const char *msg);
	int32_t rtNondetInt();
	void rtSpinStart();
	void rtSpinEnd(int32_t cond);
	void rtLoopBegin();
	int32_t rtOptBegin();
	void rtFaiZNESpinEnd();
	void rtLockZNESpinEnd();
	void rtKillThread(int32_t cond);
	void *rtHazptrAlloc();
	void rtHazptrProtect(void *hp, void *ptr);
	void rtHazptrClear(void *hp);
	void rtHazptrFree(void *hp);
	void rtHazptrRetire(void *ptr);

private:
	static constexpr size_t MAX_THREADS = 128;
	static constexpr size_t FIBER_STACK_SIZE = 2ULL * 1024 * 1024; /* 2 MiB per fiber */
	static constexpr size_t HEAP_ARENA_SIZE = 2ULL * 1024 * 1024 * 1024; /* 2 GiB virtual */
	static constexpr size_t AUTO_ARENA_SIZE = 1ULL * 1024 * 1024 * 1024; /* 1 GiB virtual */

	GenMCDriver *driver = nullptr;
	const Config *userConf = nullptr;
	std::unique_ptr<ModuleInfo> MI;
	std::shared_ptr<NativeCompiledModule> compiled;

	using EntryWrapperFn = NativeCompiledModule::EntryWrapperFn;
	EntryWrapperFn entryWrapperFn = nullptr;

	/* Memory arenas */
	uintptr_t heapBase = 0;
	size_t heapSize = 0;
	uintptr_t autoBase = 0;
	size_t autoSize = 0;
	uintptr_t stackArenaBase = 0;
	size_t stackArenaSize = 0;
	uintptr_t tlsArenaBase = 0;
	size_t tlsArenaSize = 0;
	size_t tlsStride = 0;
	std::vector<uint8_t> tlsInitTemplate;

	/* Static globals table (sorted by start address) */
	std::vector<StaticGlobalInfo> staticGlobals;
	std::vector<size_t> dirtyStaticIndices;

	/* Active heap allocation sizes (for libc realloc support) */
	std::unordered_map<uintptr_t, uint64_t> activeHeapSizes;

	/* Function pointer <-> funId / name mapping */
	std::unordered_map<void *, unsigned int> funcPtrToId;
	std::vector<void *> idToFuncPtr;
	std::unordered_map<void *, std::string> funcPtrToName;

	/* Fiber / thread state */
	FiberContext driverCtx{};
	std::vector<NativeThread> threads;
	int curTid = 0;
	int scheduledTid = 0;
	llvm::ProgramState programState = llvm::ProgramState::Main;
	llvm::ExecutionState execState = llvm::ExecutionState::Normal;

	/* Helpers */
	void allocateArenas();
	void freeArenas();

	void initFiberContext(NativeThread &thr);
	void resetThreadTls(int tid);
	void maybeYield(bool beforeLoad);
	void finishCurrentThread(SVal retVal);

	Event currPos() const { return Event(curTid, threads[curTid].globalInstructions); }
	Event incPos(uint32_t locId = 0);
	void decPos();

	bool isHeapPtr(uintptr_t p) const { return p >= heapBase && p < heapBase + heapSize; }
	bool isAutoPtr(uintptr_t p) const { return p >= autoBase && p < autoBase + autoSize; }
	bool isTlsPtr(uintptr_t p) const { return p >= tlsArenaBase && p < tlsArenaBase + tlsArenaSize; }
	bool isFiberStackPtr(uintptr_t p) const {
		return p >= stackArenaBase && p < stackArenaBase + stackArenaSize;
	}

	const StaticGlobalInfo *findStaticGlobal(uintptr_t p, size_t *outIdx = nullptr) const;
	void markStaticDirty(size_t idx);

	SAddr ptrToSAddr(void *ptr, bool *isStaticOut = nullptr, size_t *staticIdxOut = nullptr) const;
	void *saddrToPtr(SAddr addr) const;

	uint64_t loadChunk(void *ptr, uint32_t size, llvm::AtomicOrdering ord, AType atype,
			   uint32_t locId, bool allowUninit);
	void storeChunk(void *ptr, uint64_t val, uint32_t size, llvm::AtomicOrdering ord,
			AType atype, uint32_t locId);
};

#endif /* __NATIVE_EXECUTION_ENGINE_HPP__ */

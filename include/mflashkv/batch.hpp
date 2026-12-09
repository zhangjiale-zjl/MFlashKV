/*
 * 【文件导览】通用数据结构定义（CUDA 和 Ascend 两边共用这一套“取货单”格式）
 * - 你现在在：公共接口数据结构层
 * - 上游是谁：应用代码（比如 examples/ascend/block_io.hpp）照着这里的格式填单子
 * - 下游是谁：NPU 核函数（src/ascend/queue_udma.cpp、queue_protocol.hpp）照着这里的格式读单子、写回执
 */
#pragma once
#include <cstdint>
#include <type_traits>

// 昇腾毕昇编译器（Bisheng）编译 NPU 核函数代码时，会定义 __CCE_AICORE__，
// 要求显式用 __gm__ 标记“这个指针指向的是 NPU 全局显存（Global Memory）”；CPU 侧编译时它就是空的。
// Bisheng encodes global-memory address space in the pointee type.
#if defined(__CCE_AICORE__)
#define MFLASHKV_GM __gm__
#else
#define MFLASHKV_GM
#endif

namespace mflashkv {
// 空壳基类：只当一个“占位句柄”用。具体存啥由各自后端自己继承决定（昇腾里真正类型是 src/ascend/udma.hpp 中的 DeviceLink）
// Backend device links share this handle in IoBatch. Each backend owns its concrete layout.
struct IoLinkDevice {};

// 每次读写的基本单位：固定 4 KiB（4096 字节）一个块
inline constexpr uint32_t kBlockBytes = 4096;

// 操作类型：读盘（Read）或写盘（Write）
enum class Operation : uint32_t { Read, Write };

// 单个请求的执行结果状态码：
// - Pending：已发给 SSD，正在等它干完
// - Success：成功！如果是读盘，数据已经安全躺进显存了
// - NvmeError：SSD 自己报错了（具体错因看下面的 nvme_sct / nvme_sc）
// - TransportError：通信/搬运通道出故障或超时了
// - NotCompleted：还没来得及发出去（比如参数非法，或者前面某波已经失败导致后面被跳过）
enum class IoCode : uint32_t { Pending, Success, NvmeError, TransportError, NotCompleted };

// 单条请求的“回执单”
// 为什么强行对齐到 64 字节（alignas(64)）？
// 因为昇腾 AIV 核的缓存行（Cache Line）是 64 字节！让每条回执独占一行缓存，避免多个核并发写相邻回执时互相打架（伪共享）。
// One result per AIV cache line, including between adjacent per-link arrays.
struct alignas(64) IoStatus {
    IoCode code = IoCode::NotCompleted; // 结果状态码
    uint8_t nvme_sct = 0;               // SSD 返回的错误大类（Status Code Type，仅 NvmeError 时有意义）
    uint8_t nvme_sc = 0;                // SSD 返回的具体错误码（Status Code，仅 NvmeError 时有意义）
    uint16_t reserved = 0;              // 保留位，填 0
};

// 单条“取货/发货明细”：描述 1 个 4KB 块要从哪来、到哪去
struct IoRequest {
    uint64_t block_id = 0;                  // 硬盘上的相对块号（0 表示该连接允许范围的第 0 个 4KB 块）
    MFLASHKV_GM uint8_t* address = nullptr; // NPU 显存里的 4KB 缓冲区地址（读盘往这里填，写盘从这里取）
    uint32_t lkey = 0;                      // 网卡内存注册钥匙（英伟达 CUDA 用，昇腾 UDMA 不用、直接填 0）
};

// “任务列表视图”：把一堆 IoRequest 和它们的数量打包在一起
struct RequestView {
    MFLASHKV_GM const IoRequest* items = nullptr; // 请求数组的首地址（放在显存里）
    MFLASHKV_GM const uint32_t* count = nullptr;  // 指向显存里一个整数：这次实际要处理多少条请求（放显存里方便计算图重放时动态改数量）
    uint32_t capacity = 0;                        // items 数组最多能装多少条（用来防越界）
};

// “总任务单”：对应某一条 IoLink 连接的一整批读写请求
struct IoBatch {
    MFLASHKV_GM IoLinkDevice* link = nullptr; // 走哪条连接（指向显存里的 DeviceLink）
    RequestView requests{};                   // 要干的活清单（请求数组 + 数量）
    MFLASHKV_GM IoStatus* results =
        nullptr; // 回执单数组（显存里），results[i] 一一对应 items[i] 的执行结果
};

// 编译期体检：确保结构体大小和内存布局完全符合硬件/跨端约定，不会被编译器乱改
static_assert(sizeof(IoRequest) == 24);
static_assert(sizeof(IoStatus) == 64 && alignof(IoStatus) == 64);
static_assert(std::is_trivially_copyable_v<IoBatch>);

} // namespace mflashkv

#undef MFLASHKV_GM

/*
 * 【文件导览】昇腾（Ascend）读取 SSD 单个 4KB 块的程序入口
 * - 你现在在：最顶层的示例程序入口（第 1 站）
 * - 下一步跳转：按住 Ctrl/Cmd 点击 run_block_io，会跳到同目录的 block_io.hpp
 * - 它干了啥：什么复杂逻辑都没写，只是告诉 run_block_io“这次我要做 Read（读盘）操作”
 */
#include "block_io.hpp"

int main(int argc, char** argv)
{
    // 把操作类型固定为 Read（读一个 4KB 块），其余流程和 write.cc 完全共用
    return run_block_io(mflashkv::Operation::Read, argc, argv);
}

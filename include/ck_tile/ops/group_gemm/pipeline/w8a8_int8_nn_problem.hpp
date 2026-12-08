// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once

namespace ck_tile {

// Fixed widths of the native INT8 MMAC and its operand transfers.
struct Int8NNNativeMmac
{
    static constexpr int M = 16;
    static constexpr int N = 16;
    static constexpr int K = 32;
    static constexpr int WaveSize = 64;
    static constexpr int ABytesPerLane = K / (WaveSize / M);
    static constexpr int DirectLoadBytes = sizeof(unsigned) * 4; // buffer_load_dwordx4
    static constexpr int DirectLoadWaveBytes = WaveSize * DirectLoadBytes;
    static constexpr int BFragmentsPerMatrixRead = 2; // ds_read_m32x32_b8
};

// Compile-time block/warp/instruction tile geometry, mirroring ck_tile::TileGemmShape.
template <int BM_,
          int BN_,
          int BK_,
          int WM_,
          int WN_,
          int WK_ = 1,
          int WarpM_ = Int8NNNativeMmac::M,
          int WarpN_ = Int8NNNativeMmac::N,
          int WarpK_ = Int8NNNativeMmac::K>
struct Int8NNTileShape
{
    static constexpr int kM       = BM_;
    static constexpr int kN       = BN_;
    static constexpr int kK       = BK_;
    static constexpr int kWM      = WM_;
    static constexpr int kWN      = WN_;
    static constexpr int kWarpM   = WarpM_;
    static constexpr int kWarpN   = WarpN_;
    static constexpr int kWarpK   = WarpK_;
    static constexpr int kWK      = WK_;
    static constexpr int WaveSize = Int8NNNativeMmac::WaveSize;
    static constexpr int NumWarps = kWM * kWN * kWK;
    static constexpr int Threads  = NumWarps * WaveSize;
    static constexpr int AccElementsPerLane = kWarpM * kWarpN / WaveSize;
    static constexpr int TransposedAccColumnStride = WaveSize / kWarpM;
    static constexpr int AccRowStride = WaveSize / kWarpN;
    static constexpr int DirectLoadBlockBytes = Threads * Int8NNNativeMmac::DirectLoadBytes;
    static constexpr int RM       = kM / (kWM * kWarpM);
    static constexpr int RN       = kN / (kWN * kWarpN);
};


// Compile-time configuration options for Int8NNWavePrivateLsuPipeline.
struct DefaultWavePrivateOptions
{
    static constexpr bool ScaledPairLoad = false;
    static constexpr bool VectorLoadA    = false;
    static constexpr bool PairK          = false;
    static constexpr bool PreloadScale   = true;
    static constexpr bool FullTileOutput = false;
    static constexpr bool FullTileInput  = false;
    static constexpr int WaveSlots = 4;
    static constexpr bool ReverseOddGroupTiles = false;
    static constexpr bool PairReductionStores = false;
    static constexpr bool IssueAFirst = false;
    static constexpr bool SlcC = false;
    static constexpr int FixedIters = 0;
    static constexpr int MinBlocksPerCu = 1;
    static constexpr bool WideStore8 = false;
};

struct FullTileWavePrivateOptions : DefaultWavePrivateOptions
{
    static constexpr bool FullTileOutput = true;
};

struct AlignedFullTileWaveOptions : FullTileWavePrivateOptions
{
    static constexpr bool FullTileInput = true;
};

struct ScaledPairDecodeOptions : DefaultWavePrivateOptions
{
    static constexpr bool ScaledPairLoad = true;
};

struct ReverseNPairedReductionOptions : ScaledPairDecodeOptions
{
    static constexpr bool ReverseOddGroupTiles = true;
    static constexpr bool PairReductionStores = true;
    static constexpr bool FullTileInput = true;
    static constexpr bool SlcC = true;
    static constexpr int MinBlocksPerCu = 2;
    static constexpr bool WideStore8 = true;
    static constexpr int FixedIters = 16;
};

template <bool VectorA_ = true, bool PairK_ = false>
struct VectorADecodeOptions : DefaultWavePrivateOptions
{
    static constexpr bool VectorLoadA  = VectorA_;
    static constexpr bool PairK        = PairK_;
};

struct FullTileVectorAWaveOptions : VectorADecodeOptions<true>
{
    static constexpr bool FullTileOutput = true;
};

struct FullTileVectorAFirstWaveOptions : FullTileVectorAWaveOptions
{
    static constexpr bool IssueAFirst = true;
    static constexpr bool PairReductionStores = true;
    static constexpr bool FullTileInput = true;
    static constexpr bool SlcC = true;
    static constexpr bool WideStore8 = true;
    static constexpr bool ReverseOddGroupTiles = true;
    static constexpr int FixedIters = 8;
};

// Configuration values shared by the launcher, partitioner and device code.
template <class Shape, class Output, class Config>
struct Int8NNProblem
{
    using Tile = Shape;
    using OutDataType = Output;
    using ADataType = signed char;
    using BDataType = signed char;
    using AccDataType = int;
    using Options = Config;
};

enum class Int8NNMatrixSchedule
{
    Standard = 0,
    HoistedRead = 3,
    OverlapHoist = 4,
    StickyHoist = 5,
    FixedLoad = 6,
    Ring4Priority = 10,
    Ring4SlcA = 11,
    Ring4StorePriority = 12,
    Ring4SlcAPriority = 13,
    Ring4 = 15
};

enum class Int8NNMatrixWriteback
{
    Shuffle2,
    Shuffle4,
    RingCompatible
};

template <bool UseV7, int TileBand, bool PadTail, Int8NNMatrixSchedule Schedule,
          Int8NNMatrixWriteback Writeback>
struct Int8NNMatrixOptions
{
    static constexpr bool V7Schedule = UseV7;
    static constexpr int Slots = UseV7 ? 4 : 2;
    static constexpr int Band = TileBand;
    static constexpr bool Pad = PadTail;
    static constexpr bool Direct = true;
    static constexpr bool Swizzle = true;
    static constexpr bool OperandAhead = false;
    static constexpr int EpiTiles = Writeback == Int8NNMatrixWriteback::Shuffle2 ? 2 :
                                    Writeback == Int8NNMatrixWriteback::Shuffle4 ? 4 : 0;
    static constexpr int EpiSwizzle = Writeback == Int8NNMatrixWriteback::Shuffle2 ? 0 :
                                      Writeback == Int8NNMatrixWriteback::Shuffle4 ? 1 : 2;
    static constexpr int LongKPolicy = static_cast<int>(Schedule);
    static constexpr bool UseSlcA = Schedule == Int8NNMatrixSchedule::Ring4SlcA ||
                                    Schedule == Int8NNMatrixSchedule::Ring4SlcAPriority;
    static constexpr bool RaisePriority = Schedule == Int8NNMatrixSchedule::Ring4Priority ||
                                          Schedule == Int8NNMatrixSchedule::Ring4StorePriority ||
                                          Schedule == Int8NNMatrixSchedule::Ring4SlcAPriority;
    using Short = Int8NNMatrixOptions<false, (Band < 0 ? 1 : Band), Pad, Schedule, Writeback>;
};

template <int TileBand, int Columns>
struct Int8NNDecode64Options
{
    static constexpr int Band = TileBand;
    static constexpr int StoreColumns = Columns;
    static constexpr int Slots = 4;
    static constexpr bool SetPriority = true;
};

template <int TileBand, int StoreWidth>
struct Int8NNDecode64NoPriorityOptions : Int8NNDecode64Options<TileBand, StoreWidth>
{
    static constexpr bool SetPriority = false;
};

template <int Columns, bool Priority>
struct CompactDecode64Options : Int8NNDecode64Options<1, Columns>
{
    static constexpr int Slots = 2;
    static constexpr bool SetPriority = Priority;
};

template <int SlotCount>
struct CompactDecodeWaveOptions : DefaultWavePrivateOptions
{
    static_assert(SlotCount == 2 || SlotCount == 3);
    static constexpr int WaveSlots = SlotCount;
};

template <int TileBand, bool UseSlcB, class Schedule = DefaultWavePrivateOptions>
struct Int8NNWaveOptions : Schedule
{
    static constexpr int Band = TileBand;
    static constexpr bool SlcB = UseSlcB;
    static constexpr int Slots = Schedule::WaveSlots;
};

} // namespace ck_tile

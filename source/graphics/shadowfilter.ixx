module;

#include <common.hxx>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <vector>
#include <d3d10.h>

export module shadowfilter;

import common;
import dunia;
import logging;

// The sun shadow receivers filter with eight compare taps at fixed texel offsets, so the penumbra shrinks past
// the 2048 cascade. D3D10 receivers are rewritten on creation: the taps keep their 2048 spacing and each spreads
// over four samples.

using Tokens = std::vector<uint32_t>;

// SM4 opcodes.
static constexpr uint32_t nOpDiv = 14;
static constexpr uint32_t nOpDp4 = 17;
static constexpr uint32_t nOpElse = 18;
static constexpr uint32_t nOpEndIf = 21;
static constexpr uint32_t nOpIf = 31;
static constexpr uint32_t nOpLt = 49;
static constexpr uint32_t nOpMad = 50;
static constexpr uint32_t nOpMin = 51;
static constexpr uint32_t nOpMax = 52;
static constexpr uint32_t nOpCustomData = 53;
static constexpr uint32_t nOpMov = 54;
static constexpr uint32_t nOpMul = 56;
static constexpr uint32_t nOpResInfo = 61;
static constexpr uint32_t nOpSampleCmpLevelZero = 71;
static constexpr uint32_t nOpSqrt = 75;
static constexpr uint32_t nOpDclTemps = 104;

// Opcode token: opcode in bits 0..10, length in 24..30.
static constexpr uint32_t nOpcodeMask = 0x7FF;
static constexpr uint32_t nIfNonZero = 1u << 18;
static constexpr uint32_t nExtended = 0x80000000;

// Sample controls extended token: texel offsets u and v as signed 4 bit fields.
static constexpr uint32_t nExtendedTypeMask = 0x3F;
static constexpr uint32_t nExtendedSampleControls = 1;

// Operand token fields.
static constexpr uint32_t nOneComponent = 1;
static constexpr uint32_t nFourComponents = 2;
static constexpr uint32_t nSwizzleMode = 1u << 2;
static constexpr uint32_t nTypeTemp = 0;
static constexpr uint32_t nTypeImmediate = 4;
static constexpr uint32_t nTypeResource = 7;
static constexpr uint32_t nOneIndex = 1u << 20;

// DXBC container header.
static constexpr size_t nChecksumOffset = 4;
static constexpr size_t nHashedFrom = 20;
static constexpr size_t nTotalSizeOffset = 24;
static constexpr size_t nChunkCountOffset = 28;
static constexpr size_t nChunkTableOffset = 32;

// The cascade size the stock kernel was tuned at.
static constexpr float fStockCascade = 2048.0f;

// The stock kernel, in texels.
struct TexelOffset
{
    int32_t x;
    int32_t y;
};

static constexpr TexelOffset StockKernel[]
{
    { -1, -1 }, { 1, -1 }, { -1, 1 }, { 1, 1 }, { -2, 0 }, { 2, 0 }, { 0, -2 }, { 0, 2 },
};

// Container checksum: MD5 rounds over everything past the hash, with the container's own padding.

static uint32_t RotateLeft(uint32_t x, uint32_t n)
{
    return (x << n) | (x >> (32 - n));
}

static void HashBlock(std::array<uint32_t, 4>& state, const uint8_t* pBlock)
{
    static constexpr uint32_t Shifts[4][4]
    {
        { 7, 12, 17, 22 }, { 5, 9, 14, 20 }, { 4, 11, 16, 23 }, { 6, 10, 15, 21 },
    };
    static const auto Sines = []()
    {
        std::array<uint32_t, 64> table{};
        for (size_t i = 0; i < table.size(); i++)
            table[i] = static_cast<uint32_t>(std::fabs(std::sin(static_cast<double>(i + 1))) * 4294967296.0);
        return table;
    }();

    uint32_t m[16];
    std::memcpy(m, pBlock, sizeof(m));

    auto [a, b, c, d] = state;
    for (uint32_t i = 0; i < 64; i++)
    {
        uint32_t f;
        uint32_t g;
        if (i < 16)
        {
            f = (b & c) | (~b & d);
            g = i;
        }
        else if (i < 32)
        {
            f = (d & b) | (~d & c);
            g = (5 * i + 1) % 16;
        }
        else if (i < 48)
        {
            f = b ^ c ^ d;
            g = (3 * i + 5) % 16;
        }
        else
        {
            f = c ^ (b | ~d);
            g = (7 * i) % 16;
        }

        f += a + Sines[i] + m[g];
        a = d;
        d = c;
        c = b;
        b += RotateLeft(f, Shifts[i / 16][i % 4]);
    }

    state[0] += a;
    state[1] += b;
    state[2] += c;
    state[3] += d;
}

static std::array<uint32_t, 4> Checksum(const std::vector<uint8_t>& vContainer)
{
    std::array<uint32_t, 4> state{ 0x67452301, 0xEFCDAB89, 0x98BADCFE, 0x10325476 };
    const uint8_t* pData = vContainer.data() + nHashedFrom;
    const size_t nSize = vContainer.size() - nHashedFrom;
    const uint32_t nBits = static_cast<uint32_t>(nSize * 8);
    const uint32_t nBitsTail = (nBits >> 2) | 1;

    const size_t nFull = nSize - nSize % 64;
    for (size_t i = 0; i < nFull; i += 64)
        HashBlock(state, pData + i);

    const size_t nRest = nSize - nFull;
    uint8_t block[64]{};
    if (nRest >= 56)
    {
        std::memcpy(block, pData + nFull, nRest);
        block[nRest] = 0x80;
        HashBlock(state, block);

        std::memset(block, 0, sizeof(block));
        std::memcpy(block, &nBits, 4);
    }
    else
    {
        std::memcpy(block, &nBits, 4);
        std::memcpy(block + 4, pData + nFull, nRest);
        block[4 + nRest] = 0x80;
    }
    std::memcpy(block + 60, &nBitsTail, 4);
    HashBlock(state, block);
    return state;
}

// Operands

static uint32_t Swizzle(const char* sz)
{
    uint32_t n = 0;
    for (uint32_t i = 0; i < 4; i++)
        n |= static_cast<uint32_t>(std::strchr("xyzw", sz[i]) - "xyzw") << (i * 2);
    return n;
}

static Tokens Dst(uint32_t nTemp, const char* szMask)
{
    uint32_t nMask = 0;
    for (const char* p = szMask; *p; p++)
        nMask |= 1u << (std::strchr("xyzw", *p) - "xyzw");
    return { nFourComponents | (nMask << 4) | (nTypeTemp << 12) | nOneIndex, nTemp };
}

static Tokens Src(uint32_t nTemp, const char* szSwizzle)
{
    return { nFourComponents | nSwizzleMode | (Swizzle(szSwizzle) << 4) | (nTypeTemp << 12) | nOneIndex, nTemp };
}

static Tokens Resource(uint32_t nSlot, const char* szSwizzle)
{
    return { nFourComponents | nSwizzleMode | (Swizzle(szSwizzle) << 4) | (nTypeResource << 12) | nOneIndex, nSlot };
}

static uint32_t Bits(float f)
{
    uint32_t n;
    std::memcpy(&n, &f, sizeof(n));
    return n;
}

static Tokens Literal(float x, float y, float z, float w)
{
    return { nFourComponents | (nTypeImmediate << 12), Bits(x), Bits(y), Bits(z), Bits(w) };
}

static Tokens Literal(float x)
{
    return Literal(x, x, x, x);
}

static Tokens Scalar(float x)
{
    return { nOneComponent | (nTypeImmediate << 12), Bits(x) };
}

static void Emit(Tokens& out, uint32_t nOpcode, std::initializer_list<Tokens> operands)
{
    uint32_t nLength = 1;
    for (const auto& operand : operands)
        nLength += static_cast<uint32_t>(operand.size());

    out.push_back(nOpcode | (nLength << 24));
    for (const auto& operand : operands)
        out.insert(out.end(), operand.begin(), operand.end());
}

// Token count of the operand at t[i], 0 for the relative indexing no receiver uses.
static size_t OperandLength(const Tokens& t, size_t i)
{
    const uint32_t nToken = t[i];
    size_t n = (nToken & nExtended) ? 2 : 1;
    if (((nToken >> 12) & 0xFF) == nTypeImmediate)
        return n + ((nToken & 3) == nFourComponents ? 4 : nToken & 3);

    const uint32_t nDimensions = (nToken >> 20) & 3;
    for (uint32_t d = 0; d < nDimensions; d++)
    {
        if (((nToken >> (22 + d * 3)) & 7) != 0)
            return 0;
        n++;
    }
    return n;
}

// The kernel rewrite

// One stock tap, sample_c_lz dst, coord, resource, sampler, ref.
struct Tap
{
    Tokens dst;
    Tokens coord;
    uint32_t nResource;
    Tokens sampler;
    Tokens ref;
    TexelOffset offset;
};

static bool ReadTap(const Tokens& t, size_t i, Tap& tap)
{
    Tokens* operands[5]{ &tap.dst, &tap.coord, nullptr, &tap.sampler, &tap.ref };
    size_t p = i + 2;
    for (size_t n = 0; n < 5; n++)
    {
        const size_t nLength = p < t.size() ? OperandLength(t, p) : 0;
        if (nLength == 0)
            return false;

        if (operands[n])
            operands[n]->assign(t.begin() + p, t.begin() + p + nLength);
        else if (((t[p] >> 12) & 0xFF) == nTypeResource && !(t[p] & nExtended))
            tap.nResource = t[p + 1];
        else
            return false;
        p += nLength;
    }
    return true;
}

static bool IsKernelOffset(uint32_t nExtendedToken, TexelOffset& offset)
{
    if ((nExtendedToken & nExtendedTypeMask) != nExtendedSampleControls || (nExtendedToken & nExtended))
        return false;

    auto Signed4 = [](uint32_t n) { return static_cast<int32_t>(n & 8 ? n - 16 : n); };
    offset = { Signed4((nExtendedToken >> 9) & 0xF), Signed4((nExtendedToken >> 13) & 0xF) };
    for (const auto& stock : StockKernel)
    {
        if (stock.x == offset.x && stock.y == offset.y)
            return true;
    }
    return false;
}

// a: 2048 tap step in xy, then the sub sample spread in zw. b: tap centre in xy, sample in zw. c: samples.
static void EmitTap(Tokens& out, const Tap& tap, uint32_t a, uint32_t b, uint32_t c)
{
    // Cascade size from the atlas: a row of three or the 2x2 grid, so min(height, width / 2).
    Emit(out, nOpResInfo, { Dst(a, "xy"), Scalar(0.0f), Resource(tap.nResource, "xyzw") });
    Emit(out, nOpMul, { Dst(a, "z"), Src(a, "xxxx"), Literal(0.5f) });
    Emit(out, nOpMin, { Dst(a, "z"), Src(a, "zzzz"), Src(a, "yyyy") });
    Emit(out, nOpMul, { Dst(a, "z"), Src(a, "zzzz"), Literal(1.0f / fStockCascade) });
    Emit(out, nOpMax, { Dst(a, "z"), Src(a, "zzzz"), Literal(1.0f) });
    Emit(out, nOpDiv, { Dst(a, "xy"), Src(a, "zzzz"), Src(a, "xyxx") });

    // Spread sqrt((k * k - 1) / 6) texels keeps the stock tap's variance; stored over k to scale the step.
    Emit(out, nOpMad, { Dst(a, "w"), Src(a, "zzzz"), Src(a, "zzzz"), Literal(-1.0f) });
    Emit(out, nOpMul, { Dst(a, "w"), Src(a, "wwww"), Literal(1.0f / 6.0f) });
    Emit(out, nOpSqrt, { Dst(a, "w"), Src(a, "wwww") });
    Emit(out, nOpDiv, { Dst(a, "w"), Src(a, "wwww"), Src(a, "zzzz") });
    Emit(out, nOpMul, { Dst(a, "zw"), Src(a, "xxxy"), Src(a, "wwww") });

    const auto fx = static_cast<float>(tap.offset.x);
    const auto fy = static_cast<float>(tap.offset.y);
    Emit(out, nOpMad, { Dst(b, "xy"), Literal(fx, fy, 0.0f, 0.0f), Src(a, "xyxx"), tap.coord });

    const auto shadow = Resource(tap.nResource, "xxxx");
    Emit(out, nOpLt, { Dst(b, "z"), Literal(0.0f), Src(a, "wwww") });
    Emit(out, nOpIf | nIfNonZero, { Src(b, "zzzz") });

    static constexpr TexelOffset Corners[]{ { -1, -1 }, { 1, -1 }, { -1, 1 }, { 1, 1 } };
    static constexpr const char* Lanes[]{ "x", "y", "z", "w" };
    for (size_t i = 0; i < 4; i++)
    {
        const auto sx = static_cast<float>(Corners[i].x);
        const auto sy = static_cast<float>(Corners[i].y);
        Emit(out, nOpMad, { Dst(b, "zw"), Src(a, "xxzw"), Literal(0.0f, 0.0f, sx, sy), Src(b, "xxxy") });
        Emit(out, nOpSampleCmpLevelZero, { Dst(c, Lanes[i]), Src(b, "zwzz"), shadow, tap.sampler, tap.ref });
    }
    Emit(out, nOpDp4, { Dst(c, "x"), Src(c, "xyzw"), Literal(0.25f) });

    Emit(out, nOpElse, {});
    Emit(out, nOpSampleCmpLevelZero, { Dst(c, "x"), Src(b, "xyxx"), shadow, tap.sampler, tap.ref });
    Emit(out, nOpEndIf, {});

    Emit(out, nOpMov, { tap.dst, Src(c, "xxxx") });
}

static uint32_t Read32(const std::vector<uint8_t>& v, size_t nOffset)
{
    uint32_t n;
    std::memcpy(&n, v.data() + nOffset, sizeof(n));
    return n;
}

static void Write32(std::vector<uint8_t>& v, size_t nOffset, uint32_t n)
{
    std::memcpy(v.data() + nOffset, &n, sizeof(n));
}

// Rewrites the shader program's kernel taps. False leaves the shader as the game made it.
static bool RewriteProgram(const Tokens& t, Tokens& out)
{
    size_t nTempsAt = 0;
    size_t nTaps = 0;
    out.assign(t.begin(), t.begin() + 2);

    for (size_t i = 2; i < t.size();)
    {
        const uint32_t nOpcode = t[i] & nOpcodeMask;
        size_t nLength = (t[i] >> 24) & 0x7F;
        if (nOpcode == nOpCustomData)
            nLength = i + 1 < t.size() ? t[i + 1] : 0;
        if (nLength == 0 || i + nLength > t.size())
            return false;

        if (nOpcode == nOpDclTemps)
            nTempsAt = out.size() + 1;

        Tap tap;
        const bool bKernelTap = nOpcode == nOpSampleCmpLevelZero && (t[i] & nExtended) && nTempsAt != 0
            && IsKernelOffset(t[i + 1], tap.offset);
        if (bKernelTap)
        {
            if (!ReadTap(t, i, tap))
                return false;

            const uint32_t nFree = out[nTempsAt];
            EmitTap(out, tap, nFree, nFree + 1, nFree + 2);
            nTaps++;
        }
        else
        {
            out.insert(out.end(), t.begin() + i, t.begin() + i + nLength);
        }
        i += nLength;
    }

    if (nTaps == 0)
        return false;

    out[nTempsAt] += 3;
    out[1] = static_cast<uint32_t>(out.size());
    return true;
}

static bool RewriteKernel(const void* pCode, size_t nSize, std::vector<uint8_t>& vOut)
{
    const auto* pBytes = static_cast<const uint8_t*>(pCode);
    if (!pCode || nSize < nChunkTableOffset || std::memcmp(pBytes, "DXBC", 4) != 0)
        return false;

    std::vector<uint8_t> vIn(pBytes, pBytes + nSize);
    const auto hash = Checksum(vIn);
    if (std::memcmp(hash.data(), vIn.data() + nChecksumOffset, sizeof(hash)) != 0)
        return false;

    const uint32_t nChunks = Read32(vIn, nChunkCountOffset);
    if (nChunkTableOffset + nChunks * 4 > nSize)
        return false;

    for (uint32_t c = 0; c < nChunks; c++)
    {
        const uint32_t nChunk = Read32(vIn, nChunkTableOffset + c * 4);
        if (nChunk + 8 > nSize || std::memcmp(vIn.data() + nChunk, "SHDR", 4) != 0)
            continue;

        const uint32_t nBytes = Read32(vIn, nChunk + 4);
        if (nChunk + 8 + nBytes > nSize)
            return false;

        Tokens program(nBytes / 4);
        std::memcpy(program.data(), vIn.data() + nChunk + 8, program.size() * 4);

        Tokens rewritten;
        if (!RewriteProgram(program, rewritten))
            return false;

        const auto nNewBytes = static_cast<uint32_t>(rewritten.size() * 4);
        const uint32_t nGrowth = nNewBytes - nBytes;

        vOut.assign(vIn.begin(), vIn.begin() + nChunk + 8);
        vOut.resize(vOut.size() + nNewBytes);
        std::memcpy(vOut.data() + nChunk + 8, rewritten.data(), nNewBytes);
        vOut.insert(vOut.end(), vIn.begin() + nChunk + 8 + nBytes, vIn.end());

        Write32(vOut, nChunk + 4, nNewBytes);
        for (uint32_t other = 0; other < nChunks; other++)
        {
            const uint32_t nOffset = Read32(vOut, nChunkTableOffset + other * 4);
            if (nOffset > nChunk)
                Write32(vOut, nChunkTableOffset + other * 4, nOffset + nGrowth);
        }
        Write32(vOut, nTotalSizeOffset, static_cast<uint32_t>(vOut.size()));

        const auto newHash = Checksum(vOut);
        std::memcpy(vOut.data() + nChecksumOffset, newHash.data(), sizeof(newHash));
        return true;
    }
    return false;
}

// Hooks

// CD3D10Renderer, device at +38h.
static constexpr uintptr_t nRendererDevice = 0x38;

// ID3D10Device vtable slot.
static constexpr size_t nCreatePixelShaderSlot = 82;

static SafetyHookMid DeviceCreatedHook{};
static SafetyHookInline CreatePixelShaderHook{};
static std::atomic<bool> bLoggedFirst{ false };
static std::atomic<bool> bLoggedFailure{ false };

static HRESULT STDMETHODCALLTYPE CreatePixelShader(ID3D10Device* pDevice, const void* pCode, SIZE_T nSize,
                                                  ID3D10PixelShader** ppShader)
{
    std::vector<uint8_t> vPatched;
    if (RewriteKernel(pCode, nSize, vPatched))
    {
        const auto hr = CreatePixelShaderHook.stdcall<HRESULT>(pDevice, vPatched.data(), vPatched.size(), ppShader);
        if (SUCCEEDED(hr))
        {
            if (!bLoggedFirst.exchange(true))
                LogInfo("Shadow filter: sun shadow receivers rewritten");
            return hr;
        }
        if (!bLoggedFailure.exchange(true))
            LogWarn("Shadow filter: rewritten receiver refused (0x{:08X}), stock shader kept",
                    static_cast<uint32_t>(hr));
    }
    return CreatePixelShaderHook.stdcall<HRESULT>(pDevice, pCode, nSize, ppShader);
}

// FUN_10421620, past every device creation path. EDI = renderer.
static void DeviceCreated(SafetyHookContext& regs)
{
    static bool bHooked = false;
    auto* pDevice = *reinterpret_cast<ID3D10Device**>(regs.edi + nRendererDevice);
    if (bHooked || pDevice == nullptr)
        return;

    auto** ppVTable = *reinterpret_cast<void***>(pDevice);
    CreatePixelShaderHook = safetyhook::create_inline(ppVTable[nCreatePixelShaderSlot], CreatePixelShader);
    bHooked = true;
}

class ShadowFilter
{
public:
    ShadowFilter()
    {
        JackalFix::onDuniaInitEvent() += []()
        {
            if (auto* p = dunia_find("8B 47 38 50 8B CF E8 ? ? ? ? 8B CF E8 ? ? ? ? 6A 00 6A 74 E8"))
                DeviceCreatedHook = safetyhook::create_mid(p, DeviceCreated);
            else
                LogWarn("Shadow filter: D3D10 device creation not found");
        };
    }
} ShadowFilter;

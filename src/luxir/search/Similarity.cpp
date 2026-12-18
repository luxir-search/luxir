// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "Similarity.h"
#include <limits>

namespace luxir {

// pre-calculate the values to avoid a static initializer
constinit const std::array<float, 256> SmallFloat::byteToLength{
  0.0,1.0,2.0,3.0,4.0,5.0,6.0,7.0,8.0,9.0,10.0,11.0,12.0,13.0,14.0,15.0,16.0,17.0,18.0,19.0,20.0,21.0,22.0,23.0,24.0,
  25.0, 26.0, 27.0, 28.0, 29.0, 30.0, 31.0, 32.0, 33.0, 34.0, 35.0, 36.0, 37.0, 38.0, 39.0, 40.0, 42.0, 44.0, 46.0,
  48.0, 50.0, 52.0, 54.0, 56.0, 60.0, 64.0, 68.0, 72.0, 76.0, 80.0, 84.0, 88.0, 96.0, 104.0, 112.0, 120.0, 128.0, 136.0,
  144.0, 152.0, 168.0, 184.0, 200.0, 216.0, 232.0, 248.0, 264.0, 280.0, 312.0, 344.0, 376.0, 408.0, 440.0, 472.0, 504.0,
  536.0, 600.0, 664.0, 728.0, 792.0, 856.0, 920.0, 984.0, 1048.0, 1176.0, 1304.0, 1432.0, 1560.0, 1688.0, 1816.0,
  1944.0, 2072.0, 2328.0, 2584.0, 2840.0, 3096.0, 3352.0, 3608.0, 3864.0, 4120.0, 4632.0, 5144.0, 5656.0, 6168.0,
  6680.0, 7192.0, 7704.0, 8216.0, 9240.0, 10264.0, 11288.0, 12312.0, 13336.0, 14360.0, 15384.0, 16408.0, 18456.0,
  20504.0, 22552.0, 24600.0, 26648.0, 28696.0, 30744.0, 32792.0, 36888.0, 40984.0, 45080.0, 49176.0, 53272.0, 57368.0,
  61464.0, 65560.0, 73752.0, 81944.0, 90136.0, 98328.0, 106520.0, 114712.0, 122904.0, 131096.0, 147480.0, 163864.0,
  180248.0, 196632.0, 213016.0, 229400.0, 245784.0, 262168.0, 294936.0, 327704.0, 360472.0, 393240.0, 426008.0,
  458776.0, 491544.0, 524312.0, 589848.0, 655384.0, 720920.0, 786456.0, 851992.0, 917528.0, 983064.0, 1048600.0,
  1179672.0, 1310744.0, 1441816.0, 1572888.0, 1703960.0, 1835032.0, 1966104.0, 2097176.0, 2359320.0, 2621464.0,
  2883608.0, 3145752.0, 3407896.0, 3670040.0, 3932184.0, 4194328.0, 4718616.0, 5242904.0, 5767192.0, 6291480.0,
  6815768.0, 7340056.0, 7864344.0, 8388632.0, 9437208.0, 10485784.0, 11534360.0, 12582936.0, 13631512.0, 14680088.0,
  15728664.0, 16777240.0, 18874392.0, 20971544.0, 23068696.0, 25165848.0, 27263000.0, 29360152.0, 31457304.0,
  33554456.0, 37748760.0, 41943064.0, 46137368.0, 50331672.0, 54525976.0, 58720280.0, 62914584.0, 67108888.0,
  75497496.0, 83886104.0, 92274712.0, 100663320.0, 109051928.0, 117440536.0, 125829144.0, 134217752.0, 150994968.0,
  167772184.0, 184549400.0, 201326616.0, 218103832.0, 234881048.0, 251658264.0, 268435480.0, 301989912.0, 335544344.0,
  369098776.0, 402653208.0, 436207640.0, 469762072.0, 503316504.0, 536870936.0, 603979800.0, 671088664.0, 738197528.0,
  805306392.0, 872415256.0, 939524120.0, 1006632984.0, 1073741848.0, 1207959576.0, 1342177304.0, 1476395032.0,
  1610612760.0, 1744830488.0, 1879048216.0, 2013265944.0
};

Similarity::BM25Scorer::BM25Scorer(float boost, float k1, float b, float idf, float avgdl,
                                 bool hasNorms)
  : TermScorer(Kind::BM25), weight(boost*idf), boost(boost), k1(k1), b(b), idf(idf), avgdl(avgdl)
{
  // k1 = 0 scores presence only. Filled directly: for a tiny avgdl,
  // length / avgdl overflows and 0 * infinity would give NaN.
  if (k1 == 0.0f) {
    invNorm.fill(std::numeric_limits<float>::infinity());
    return;
  }
  if (!hasNorms) {
    invNorm.fill(1.0f / k1);
    return;
  }
  // OPT: If we know the max doc length, we only need to populate the norm cache up to that point (and it could be
  // sized down... so we'd want to pass in a pool to avoid heap allocation.)
  // But for any of that, we would need to track max length and update when docs are expunged.

  for (auto i = 0u; i < invNorm.size(); i++) {
    auto fieldLength = SmallFloat::decodeLengthByte((uint8_t)i);
    invNorm[i] = bm25InvNorm(k1, b, fieldLength, avgdl);
  }

  // We could also choose to not precompute this if docCount for the term is less than 256 (actually we should base
  // it only on segments this scorer will be used to score, so not a global count)
  // It's unclear how much that happens.
}

} // end namespace

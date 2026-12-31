// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// Impact points dominated by a smaller norm and a greater tf cannot
// contribute to the tf ceiling at any length.
class JointTerm : private DocsEnumMeta {
public:
  static constexpr int CODES = 256;
  struct Band {
    int32_t from = -1, past = -1;
    int32_t group = -1;
    std::array<int32_t, CODES> tf;
  };

private:
  const TermsEnum::PostingsState& state;
  const NormsReader& norms;
  int32_t maxDoc;
  Band local;
  Band segment;

  int32_t total() const { return (int32_t)std::clamp<int64_t>(state.totalTermFreq, 1, INT32_MAX); }

public:
  JointTerm(const TermsEnum::PostingsState& state, const NormsReader& norms, int32_t maxDoc)
      : DocsEnumMeta(state), state(state), norms(norms), maxDoc(maxDoc) {}

  // Calls put(tf, norm) for the segment: no document of that norm or a smaller one has the
  // term more often than the last tf before the next norm. Both ascend.
  template <class Put>
  void visitSegment(Put&& put) const {
    if (state.docsStart == state.docsEnd) put(total(), norms.value(state.pulsedDoc));
    else if (visitTermImpactFrontier(put) == 0) put(total(), 0);
  }

  const Band& at(bool whole, int32_t doc) {
    auto& band = whole ? segment : local;
    if (band.from <= doc && doc < band.past) return band;
    int32_t filled = 0, most = 0;
    auto put = [&](int32_t tf, int32_t norm) {
      assert(filled <= norm);
      std::fill(band.tf.data() + filled, band.tf.data() + norm, most);
      filled = norm;
      most = std::max(most, tf);
    };
    band.from = 0;
    band.past = maxDoc;
    if (whole) {
      visitSegment(put);
    } else if (state.docsStart == state.docsEnd) {
      auto pulse = state.pulsedDoc;
      band.from = doc < pulse ? 0 : doc;
      band.past = doc < pulse ? pulse : doc == pulse ? pulse + 1 : maxDoc;
      if (doc == pulse) put(total(), norms.value(pulse));
    } else if (numImpactGroups() == 0) {
      put(total(), 0);
    } else if (!hasGroupTable()) {
      int32_t last = groupLastDoc(0);
      band.from = doc <= last ? 0 : last + 1;
      band.past = doc <= last ? last + 1 : maxDoc;
      if (doc <= last && visitTermImpactFrontier(put) == 0) {
        const auto corner = groupImpactBounds(0);
        put(corner.spanMaxTf, corner.spanMinNorm);
      }
    } else {
      int32_t group = groupContainingFrom(doc >= band.from ? std::max(0, band.group) : 0, doc);
      band.group = group;
      band.from = group == 0 ? 0 : groupLastDoc(group - 1) + 1;
      if (group < numImpactGroups()) {
        band.past = groupLastDoc(group) + 1;
        visitGroupImpactFrontier(group, put);
      }
    }
    std::fill(band.tf.data() + filled, band.tf.data() + CODES, most);
    return band;
  }
};

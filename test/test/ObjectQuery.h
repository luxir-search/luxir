// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "test/LocalReq.h"

namespace luxir::test {

inline std::vector<std::string> objectQueryIds(LuxirNode& node, bool phrase = false) {
  auto req = localReq(node.getSearchEngine());
  auto& top = req->collection("main").topDocs("q");
  if (phrase) top.phraseQuery("text_w", {"needle", "thread"});
  else top.matchQuery("text_w", "needle");
  top.fields({"id"}).limit(-1);
  req->execute(-2);
  EXPECT_TRUE(req->ok()) << req->errorMsg();
  std::vector<std::string> ids;
  for (const auto& doc : req->getAllDocs()) {
    if (const auto* id = find(doc, "id")) ids.push_back(std::get<std::string>(*id));
  }
  std::ranges::sort(ids);
  return ids;
}

} // namespace luxir::test

test_that("tier ladder and config identity hold", {
  expect_equal(kogumo_tiers(),
               c("micro", "nano", "nano-v1.5", "pico", "femto", "atto", "zepto"))
  for (tier in kogumo_tiers()) {
    cfg <- kogumo_config(tier)
    # identity holds except pico (48*2=96 vs icl 128, needs row
    # projection); see TRANSLATION.md
    if (tier != "pico") {
      expect_equal(cfg$cell_channels * cfg$num_readout_tokens,
                   cfg$icl_channels)
    }
    expect_equal(cfg$num_quantiles, 99L)
    expect_match(cfg$hf_repo, tier)
  }
})

test_that("nano-v1.5 tier registration holds", {
  cfg <- kogumo_config("nano-v1.5")
  expect_equal(cfg$hf_repo,
               "Nanite-Labs/nanites-kogumo-nano-v1.5-tabular")
  expect_equal(cfg$hf_revision,
               "75051c943774bf9d87074ba5faac1d48c514ed72")
  expect_equal(kogumo:::.kogumo_context_cap("nano-v1.5"), 16384L)
  expect_equal(cfg$params_m, kogumo_config("nano")$params_m)
  expect_false("nano-v1.5" %in% cfg$cls_tiers)
})

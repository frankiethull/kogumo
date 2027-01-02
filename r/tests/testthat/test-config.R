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

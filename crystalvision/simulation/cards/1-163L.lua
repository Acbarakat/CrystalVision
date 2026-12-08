return {
  power_grants = { { amount = 1000, scale = "other_forwards" } },
  activated = {
    cp_cost = { "Water", "Water" },
    dull_source = true,
    on_resolve = function(ctx)
      local source = ctx:source()
      source:grant_keyword("Brave")
      source:set_attack_limit(ctx:controller_damage())
    end
  }
}

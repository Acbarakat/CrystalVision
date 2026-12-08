return {
  power_grants = { { amount = 1000, scale = "backups" } },
  activated = {
    cp_cost = { "Lightning" },
    dull_source = true,
    on_resolve = function(ctx)
      local source = ctx:source()
      source:gain_power(2000)
      source:grant_keyword("Haste")
      source:grant_keyword("First Strike")
    end
  }
}

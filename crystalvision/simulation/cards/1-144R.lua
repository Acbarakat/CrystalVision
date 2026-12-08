-- Ramza: Shout is a Special ability: 《S》《雷》 (no dull icon).
return {
  power_grants = { { amount = 1000, scale = "backups" } },
  activated = {
    cp_cost = { "Lightning" },
    special_discard = true,
    on_resolve = function(ctx)
      local source = ctx:source()
      source:gain_power(2000)
      source:grant_keyword("Haste")
      source:grant_keyword("First Strike")
    end
  }
}

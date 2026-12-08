-- Tidus: Blitz Ace is a Special ability: 《S》《水》《水》 (no dull icon).
return {
  power_grants = { { amount = 1000, scale = "other_forwards" } },
  activated = {
    cp_cost = { "Water", "Water" },
    special_discard = true,
    on_resolve = function(ctx)
      local source = ctx:source()
      source:grant_keyword("Brave")
      source:set_attack_limit(ctx:controller_damage())
    end
  }
}

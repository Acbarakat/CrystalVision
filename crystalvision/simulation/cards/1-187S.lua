-- Cloud (VII): cheaper per VII Forward, global attack power, Climhazzard.
return {
    cost_reduction_per_category = { category = "VII", amount = 1 },
    global_attack = true,
    on_attack = function(ctx) local target = ctx:attacked_forward(); if target then target:gain_power(1000) end end,
    activated = { cp_cost = { "Fire", "any" }, dull_source = true, special_discard = true,
        on_resolve = function(ctx) local target = ctx:choose_forward(); if target then target:deal_damage(8000) end end }
}

-- Gilgamesh: cannot be returned by opponent's Summons/abilities; Divider threshold.
return {
    unreturnable_by_opponent = true,
    activated = { cp_cost = { "Lightning", "Lightning" }, on_resolve = function(ctx)
        ctx:source():gain_power(1000)
    end },
    activated2 = { cp_cost = { "Lightning", "Lightning" }, special_discard = true,
        min_controller_damage = 4,
        on_resolve = function(ctx) local t = ctx:choose_forward(); if t then t:destroy() end end }
}

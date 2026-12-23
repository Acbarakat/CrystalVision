-- Angeal Penance (3-099R): Angeal Penance is also [Card Name (Angeal)] in
-- all situations.
-- Haste
-- When Angeal Penance deals damage to your opponent, choose 1 damaged
-- Forward. Break it.
return {
    also_named = { "Angeal" },
    on_damage_opponent = function(ctx)
        local target = ctx:choose_target({ kind = "Forward", damaged = true })
        if target then target:destroy() end
    end,
}

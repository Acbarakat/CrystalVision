-- Palom (Forward): When Palom enters your field other than from your hand,
-- choose 1 Forward. You may deal it 7000 damage.
-- Comet 《S》《Dull》, Dull 1 active [Card Name (Porom)]: Deal your opponent 1
-- point of damage.
return {
    on_enter = function(ctx)
        if ctx:entered_from() == "hand" then return end
        local target = ctx:choose_target({ kind = "Forward" })
        if target and ctx:may() then target:deal_damage(7000) end
    end,
    activated = {
        dull_source = true,
        dull_named = "Porom",
        special_discard = true,
        on_resolve = function(ctx)
            ctx:damage_opponent(1)
        end,
    },
}

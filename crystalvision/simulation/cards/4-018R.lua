-- Bomb (4-018R): 《火》: Until the end of the turn, Bomb also becomes a Forward
-- with 5000 power and "Put Bomb into the Break Zone: Deal 4000 damage to all
-- Forwards." You can only use this ability once per turn.
return {
    activated = {
        cp_cost = { "Fire" },
        once_per_turn = true,
        on_resolve = function(ctx)
            ctx:source():becomes_forward(5000, "end_of_turn")
        end,
    },
    -- The granted ability: only while Bomb is a Forward after using the
    -- ability above (not when another card made it a Forward).
    activated2 = {
        discard_source = true,
        condition = function(ctx)
            local bomb = ctx:source().permanent
            return bomb.temporary_forward and bomb.abilities_used_turn ~= nil
        end,
        on_resolve = function(ctx)
            for _, forward in ipairs(ctx:all_matching({ kind = "Forward" })) do
                forward:deal_damage(4000)
            end
        end,
    },
}

-- Ark (19-105H): The cost required to cast Ark is reduced by 1 for each CP
-- required to cast the highest cost Dark Forward you control.
-- Choose 1 Forward opponent controls. Break it. Your opponent discards 2
-- cards.
-- BLOCKED (not scripted): "The cost required to cast Ark is reduced by 1 for
-- each CP required to cast the highest cost Dark Forward you control." (needs a
-- cost reduction scaled by another card's cost)
return {
    on_play = function(ctx)
        local target = ctx:choose_target({ kind = "Forward", scope = "opponent" })
        if not target then return end
        target:destroy()
        ctx:discard_from_hand("opponent", 2)
    end,
}

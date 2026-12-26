-- Leviathan (4-143R, Summon): EX BURST Choose 1 Forward you control and 1
-- Forward opponent controls. Return them to their owners' hand.
return {
    on_play = function(ctx)
        local mine = ctx:choose_target({ kind = "Forward", scope = "mine" })
        local theirs = ctx:choose_target({ kind = "Forward", scope = "opponent" })
        if mine then mine:return_to_hand() end
        if theirs then theirs:return_to_hand() end
    end,
}

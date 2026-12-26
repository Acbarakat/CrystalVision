-- Hecatoncheir (4-093R, Summon): Choose 1 Forward you control and 1 Forward
-- opponent controls. Each Forward deals damage equal to its power to the other.
return {
    on_play = function(ctx)
        local mine = ctx:choose_target({ kind = "Forward", scope = "mine" })
        local theirs = ctx:choose_target({ kind = "Forward", scope = "opponent" })
        if not mine or not theirs then return end
        local mine_power, their_power = mine:power(), theirs:power()
        mine:deals_damage_to(theirs, mine_power)
        theirs:deals_damage_to(mine, their_power)
    end,
}

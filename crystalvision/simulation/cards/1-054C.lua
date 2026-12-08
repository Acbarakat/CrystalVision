-- Dark Knight: 《Ice》《Ice》: Deal 1000 damage to all the Forwards opponent
-- controls.
return {
    activated = {
        cp_cost = { "Ice", "Ice" },
        on_resolve = function(ctx)
            ctx:deal_damage_opponent_forwards(1000)
        end,
    },
}

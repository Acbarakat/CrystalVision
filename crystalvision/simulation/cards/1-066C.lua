-- Dancer: 《Dull》: Deal 1000 damage to all the Forwards opponent controls.
return {
    activated = {
        dull_source = true,
        on_resolve = function(ctx)
            ctx:deal_damage_opponent_forwards(1000)
        end,
    },
}

-- Magus (Fire): when it enters the field, deal 3000 damage to all
-- Forwards opponent controls.
return {
    on_enter = function(ctx)
        ctx:deal_damage_opponent_forwards(3000)
    end,
}

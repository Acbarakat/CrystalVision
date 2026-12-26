-- Marauder (4-017R): When Marauder attacks, Marauder gains +8000 power until
-- the end of the turn.
return {
    on_attack = function(ctx)
        ctx:source():gain_power(8000)
    end,
}

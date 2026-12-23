-- Ward: When Ward attacks, Ward gains +3000 power until the end of the turn.
return {
    on_attack = function(ctx)
        ctx:source():gain_power(3000)
    end,
}

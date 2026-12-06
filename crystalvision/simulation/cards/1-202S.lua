-- Vincent: when Vincent attacks, it gains First Strike until end of turn.
return {
    on_attack = function(ctx)
        ctx:source():grant_keyword("First Strike")
    end,
}

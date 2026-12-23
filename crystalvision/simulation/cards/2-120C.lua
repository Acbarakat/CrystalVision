-- Dragoon: 《Lightning》: Dragoon gains First Strike until the end of the turn.
return {
    activated = {
        cp_cost = { "Lightning" },
        on_resolve = function(ctx)
            ctx:source():grant_keyword("First Strike")
        end,
    },
}

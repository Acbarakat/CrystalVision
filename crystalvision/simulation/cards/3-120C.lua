-- Dragoon (3-120C): 《雷》: Dragoon gains Haste until the end of the turn.
return {
    activated = {
        cp_cost = { "Lightning" },
        on_resolve = function(ctx)
            ctx:source():grant_keyword("Haste")
        end,
    },
}

-- Green Dragon (Monster): 《1》: until end of turn, it also becomes a Forward
-- with 7000 power. Only usable once per turn. (Note: CP requirement is
-- generic here; a matching-element CP is not needed.)
return {
    activated = {
        cp_cost = { "any" },
        once_per_turn = true,
        on_resolve = function(ctx)
            ctx:source():becomes_forward(7000, "end_of_turn")
        end,
    },
}

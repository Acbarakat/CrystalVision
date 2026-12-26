-- Bangaa Thief (4-088C): 《土》: Until the end of the turn, Bangaa Thief also
-- becomes a Forward with 7000 power and Brave. You can only use this ability
-- once per turn.
return {
    activated = {
        cp_cost = { "Earth" },
        once_per_turn = true,
        on_resolve = function(ctx)
            local source = ctx:source()
            source:becomes_forward(7000, "end_of_turn")
            if source:is_on_field() then source:grant_keyword("Brave") end
        end,
    },
}

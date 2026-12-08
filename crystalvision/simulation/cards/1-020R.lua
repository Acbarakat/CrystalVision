-- Fang (XIII): The cost required to cast Card Name Bahamut is reduced by 2
-- (it cannot become 0). When Fang attacks, Fang gains First Strike until the
-- end of the turn.
return {
    summon_cost_reduction = { card_name = "Bahamut", amount = 2, floor = 1 },
    on_attack = function(ctx)
        ctx:source():grant_keyword("First Strike")
    end,
}

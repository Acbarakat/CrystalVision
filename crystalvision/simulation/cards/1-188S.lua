-- Zangan: the first paragraph is the EX Burst and on-entry ability.
return {
    on_enter = function(ctx)
        if ctx:may() then ctx:search_card_name("Tifa") end
    end,
    on_ex_burst = function(ctx)
        if ctx:may() then ctx:search_card_name("Tifa") end
    end,
    static_grants = {
        { keyword = "Haste", card_name = "Tifa", max_cost = 4 },
    },
}

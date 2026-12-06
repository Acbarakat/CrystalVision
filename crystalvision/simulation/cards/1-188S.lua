-- Zangan: the first paragraph is the EX Burst and on-entry ability.
return {
    on_enter = function(ctx)
        ctx:search_card_name("Tifa")
    end,
    on_ex_burst = function(ctx)
        ctx:search_card_name("Tifa")
    end,
    static_grants = {
        { keyword = "Haste", card_name = "Tifa", max_cost = 4 },
    },
}

-- G'raha Tia (20-090H): If you control a [Job (Standard Unit Category XIV)]
-- Character, G'raha Tia gains +3000 power.
-- When G'raha Tia enters the field, you may pay 《X》. When you do so, search
-- for 1 [Job (Scion of the Seventh Dawn)] Forward of cost X and play it onto
-- the field.
return {
    power_grants = {
        {
            amount = 3000, scale = "self",
            condition = { scope = "mine", job = "Standard Unit", category = "XIV", min = 1 },
        },
    },
    on_enter = function(ctx)
        local labels, cost = {}, {}
        for x = 1, 10 do labels[x] = "X = " .. x end
        local x = ctx:choose_option(labels)
        for i = 1, x do cost[i] = "any" end
        if not ctx:may_pay(cost) then return end
        local held = {}
        for _, mine in ipairs(ctx:all_matching({ scope = "mine" })) do
            if not mine:card().generic then held[#held + 1] = mine:card_name() end
        end
        local card = ctx:search({ kind = "Forward", job = "Scion of the Seventh Dawn", cost = { x }, exclude_name = held })
        if card then ctx:play_card(card) end
    end,
}

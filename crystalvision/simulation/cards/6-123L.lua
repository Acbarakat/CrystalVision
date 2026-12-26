-- Minwu (6-123L): When Minwu enters the field, reveal the top 5 cards of your
-- deck. Add 1 Summon among them to your hand and return the other cards to the
-- bottom of your deck in any order.
-- When Minwu attacks, you may cast 1 Summon of cost 4 or less from your hand
-- without paying the cost.
return {
    on_enter = function(ctx)
        local revealed = ctx:reveal_top(5)
        local offered, labels, rest = {}, {}, {}
        for index, card in ipairs(revealed) do
            if ctx:count_cards({ card }, { kind = "Summon" }) == 1 then
                offered[#offered + 1] = index
                labels[#labels + 1] = card.code .. " " .. card.name
            end
        end
        -- Positions, not cards: two copies of one card compare equal in Lua.
        local taken
        if #offered > 0 then taken = offered[ctx:choose_option(labels)] end
        for index, card in ipairs(revealed) do
            if index ~= taken then rest[#rest + 1] = card end
        end
        -- The rest leave first: a second copy among them would otherwise pick
        -- the taken card back up from the hand (#136).
        ctx:put_cards_on_bottom(rest)
        if taken then ctx:add_to_hand(revealed[taken]) end
    end,
    on_attack = function(ctx)
        ctx:cast_summon_from_hand({ max_cost = 4, optional = true })
    end,
}

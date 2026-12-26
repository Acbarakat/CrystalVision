-- Ricard (19-084R): When Ricard enters the field, reveal the top 5 cards of
-- your deck. Add 1 Lightning card among them to your hand and return the other
-- cards to the bottom of your deck in any order.
-- 《ダル》, put Ricard into the Break Zone: Choose 1 Forward. It gains First
-- Strike until the end of the turn.
local FORWARD = { kind = "Forward" }
return {
    on_enter = function(ctx)
        local revealed = ctx:reveal_top(5)
        local offered, labels, rest = {}, {}, {}
        for index, card in ipairs(revealed) do
            if ctx:count_cards({ card }, { element = "Lightning" }) == 1 then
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
    activated = {
        dull_source = true,
        discard_source = true,
        condition = function(ctx) return ctx:has_target(FORWARD) end,
        on_resolve = function(ctx)
            local target = ctx:choose_target(FORWARD)
            if target then target:grant_keyword("First Strike") end
        end,
    },
}

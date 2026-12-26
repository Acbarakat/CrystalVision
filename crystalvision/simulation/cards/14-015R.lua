-- Zenos (14-015R): When Zenos enters the field, reveal the top 5 cards of your
-- deck. Add up to 2 [Category (XIV)] Forwards among them to your hand, and put
-- the rest of the cards into the Break Zone.
-- When Zenos attacks, all the [Category (XIV)] Forwards you control gain Haste
-- until the end of the turn.
local WANTED = { kind = "Forward", category = "XIV" }
return {
    on_enter = function(ctx)
        local revealed = ctx:reveal_top(5)
        -- Positions, not cards: two copies of one card compare equal in Lua.
        local taken = {}
        for _ = 1, 2 do
            local offered, labels = {}, {}
            for index, card in ipairs(revealed) do
                if not taken[index] and ctx:count_cards({ card }, WANTED) == 1 then
                    offered[#offered + 1] = index
                    labels[#labels + 1] = card.code .. " " .. card.name
                end
            end
            if #offered == 0 then break end
            labels[#labels + 1] = "No more cards"
            local index = offered[ctx:choose_option(labels)]
            if not index then break end
            taken[index] = true
        end
        -- Top card first, with draw and mill: they move exactly that card,
        -- while add_to_hand can pick up another copy instead (#136).
        for index = 1, #revealed do
            if taken[index] then
                ctx:draw(1)
            else
                ctx:mill("mine", 1)
            end
        end
    end,
    on_attack = function(ctx)
        for _, forward in ipairs(ctx:all_matching({ kind = "Forward", scope = "mine", category = "XIV", snapshot = true })) do
            forward:grant_keyword("Haste")
        end
    end,
}

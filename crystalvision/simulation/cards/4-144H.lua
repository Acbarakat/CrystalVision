-- Relm (4-144H): EX BURST When Relm enters the field, reveal the top 5 cards
-- of your deck. Add 1 Monster among them to your hand and return the other
-- cards to the bottom of your deck in any order.
-- 《ダル》: Choose 1 Monster. Until the end of the turn, it also becomes a
-- Forward with 7000 power.
local function sketch(ctx)
    local revealed = ctx:reveal_top(5)
    local monsters, labels, rest = {}, {}, {}
    for _, card in ipairs(revealed) do
        if card.card_type == "Monster" then
            monsters[#monsters + 1] = card
            labels[#labels + 1] = card.code .. " " .. card.name
        end
    end
    local taken
    if #monsters > 0 then taken = monsters[ctx:choose_option(labels)] end
    for _, card in ipairs(revealed) do
        if card ~= taken then rest[#rest + 1] = card end
    end
    if taken then ctx:add_to_hand(taken) end
    ctx:put_cards_on_bottom(rest)
end

local MONSTER = { kind = "Monster" }
return {
    on_enter = sketch,
    on_ex_burst = sketch,
    activated = {
        dull_source = true,
        condition = function(ctx) return ctx:has_target(MONSTER) end,
        on_resolve = function(ctx)
            local target = ctx:choose_target(MONSTER)
            if target then target:becomes_forward(7000, "end_of_turn") end
        end,
    },
}

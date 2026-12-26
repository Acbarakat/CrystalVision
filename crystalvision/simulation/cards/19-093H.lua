-- Strago (19-093H): EX BURST When Strago enters the field or is put from the
-- field into the Break Zone, reveal the top 4 cards of your deck. Add 1
-- [Category (VI)] Character among them to your hand and return the other cards
-- to the bottom of your deck in any order.
-- Revenge Blast 《S》: Choose 1 Forward. Until the end of the turn, it loses
-- 2000 power for each point of damage you have received.
local FORWARD = { kind = "Forward" }
local function read(ctx)
    local revealed = ctx:reveal_top(4)
    local offered, labels, rest = {}, {}, {}
    for index, card in ipairs(revealed) do
        if ctx:count_cards({ card }, { kind = "Character", category = "VI" }) == 1 then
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
end
return {
    on_enter = read,
    on_ex_burst = read,
    on_leave_field = function(ctx)
        if ctx:leave_zone() == "break_zone" then read(ctx) end
    end,
    activated = {
        special_discard = true,
        condition = function(ctx) return ctx:has_target(FORWARD) end,
        on_resolve = function(ctx)
            local target = ctx:choose_target(FORWARD)
            local damage = ctx:controller_damage()
            if target and damage > 0 then target:gain_power(-2000 * damage) end
        end,
    },
}

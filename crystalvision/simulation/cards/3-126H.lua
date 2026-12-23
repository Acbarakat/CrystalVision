-- Eiko (3-126H): 《水》《水》《ダル》, put Eiko into the Break Zone: Choose 4
-- Summons in your Break Zone. Add 1 of them to your hand, and remove the
-- rest from the game.
local SUMMONS = { zone = "break_zone", kind = "Summon" }
return {
    activated = {
        cp_cost = { "Water", "Water" },
        dull_source = true,
        discard_source = true,
        -- Exactly 4 Summons are needed (Game Research ruling).
        condition = function(ctx) return ctx:count(SUMMONS) >= 4 end,
        on_resolve = function(ctx)
            local chosen = ctx:select_cards({ zone = "break_zone", kind = "Summon", count = 4 })
            if #chosen < 4 then return end
            local labels = {}
            for index, card in ipairs(chosen) do labels[index] = card.code .. " " .. card.name end
            local keep = ctx:select_option(labels)
            for index, card in ipairs(chosen) do
                if index == keep then ctx:add_to_hand(card) else ctx:remove_card_from_game(card) end
            end
        end,
    },
}

-- Aerith (11-139S): When Aerith enters the field, choose up to 2 [Category
-- (VII)] Characters in your Break Zone other than [Card Name (Aerith)]. Add
-- them to your hand.
-- 《1》《ダル》, put Aerith into the Break Zone: Select 1 of the 2 following
-- actions. "Choose 1 [Category (VII)] Forward you control. Dull it. It gains
-- ‘This Forward cannot be broken’ until the end of the turn." "Choose 1 Dark
-- Forward. Break it."
local ALLY = { kind = "Forward", scope = "mine", category = "VII" }
local DARK = { kind = "Forward", element = "Dark" }
return {
    on_enter = function(ctx)
        local cards = ctx:select_cards({ kind = "Character", category = "VII", exclude_name = "Aerith", count = 2, up_to = true })
        for _, card in ipairs(cards) do ctx:add_to_hand(card) end
    end,
    activated = {
        cp_cost = { "any" },
        dull_source = true,
        discard_source = true,
        on_resolve = function(ctx)
            local mode = ctx:select_mode({
                "Dull a Category VII Forward you control. It cannot be broken this turn.",
                "Break a Dark Forward.",
            }, { ctx:has_target(ALLY), ctx:has_target(DARK) })
            if mode == 1 then
                local target = ctx:choose_target(ALLY)
                if not target then return end
                target:dull()
                target:prevent_break()
            elseif mode == 2 then
                local target = ctx:choose_target(DARK)
                if target then target:destroy() end
            end
        end,
    },
}

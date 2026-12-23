-- Zack (3-012L): When Zack enters the field, all the Forwards you control
-- gain +2000 power until the end of the turn.
-- When Zack is put from the field into the Break Zone, you may search for 1
-- [Card Name (Cloud)] of cost 4 or less, and add it to your hand or play it
-- onto the field dull.
return {
    on_enter = function(ctx)
        -- Only the Forwards on the field when it triggered (CR 11.12.4.2).
        for _, forward in ipairs(ctx:all_matching({ kind = "Forward", scope = "mine", snapshot = true })) do
            forward:gain_power(2000)
        end
    end,
    on_leave_field = function(ctx)
        if ctx:leave_zone() ~= "break_zone" then return end
        if not ctx:may() then return end
        local card = ctx:search({ name = "Cloud", max_cost = 4 })
        if not card then return end
        local choice = ctx:choose_option({ "Add it to your hand.", "Play it onto the field dull." })
        -- A Cloud that cannot be played (one is already on the field) is
        -- added to the hand instead of being lost.
        if choice == 2 and ctx:play_card(card, true) then return end
        ctx:add_to_hand(card)
    end,
}

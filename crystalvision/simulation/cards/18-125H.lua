-- Onion Knight (18-125H): When Onion Knight enters the field, select 1 of the
-- 2 following actions.
-- "Choose 1 damaged Forward. Break it."
-- "Choose 1 Forward opponent controls. Return it to its owner's hand."
-- When Onion Knight is put from the field into the Break Zone, you may pay
-- 《1》. When you do so, search for 1 [Card Name (Onion Knight)] and play it
-- onto the field.
local DAMAGED = { kind = "Forward", damaged = true }
local OPPOSING = { kind = "Forward", scope = "opponent" }
return {
    on_enter = function(ctx)
        local mode = ctx:select_mode({
            "Break a damaged Forward.",
            "Return an opponent's Forward to its owner's hand.",
        }, { ctx:has_target(DAMAGED), ctx:has_target(OPPOSING) })
        if mode == 1 then
            local target = ctx:choose_target(DAMAGED)
            if target then target:destroy() end
        elseif mode == 2 then
            local target = ctx:choose_target(OPPOSING)
            if target then target:return_to_hand() end
        end
    end,
    on_leave_field = function(ctx)
        if ctx:leave_zone() ~= "break_zone" then return end
        if not ctx:may_pay({ "any" }) then return end
        local card = ctx:search({ name = "Onion Knight" })
        if card then ctx:play_card(card) end
    end,
}

-- Porom (9-115R): EX BURST When Porom is put from the field into the Break
-- Zone, choose 1 Summon in your Break Zone. Add it to your hand.
local function recover(ctx) ctx:return_card_from_break_zone({ type = "Summon" }) end
return {
    on_ex_burst = recover,
    on_leave_field = function(ctx)
        if ctx:leave_zone() == "break_zone" then recover(ctx) end
    end,
}

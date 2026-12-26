-- Chocobo (4-063C): When Chocobo enters the field, choose 1 Forward other than
-- Chocobo. It gains Haste until the end of the turn.
-- "Other than Chocobo" is other than this card (CR 5.2.4.1).
return {
    on_enter = function(ctx)
        local target = ctx:choose_target({ kind = "Forward", exclude_self = true })
        if target then target:grant_keyword("Haste") end
    end,
}

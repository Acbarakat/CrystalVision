-- Wind Drake (3-067R): 《ダル》: Choose 1 Forward you control other than Wind
-- Drake. Return it and Wind Drake to their owners' hand.
return {
    activated = {
        dull_source = true,
        on_resolve = function(ctx)
            local target = ctx:choose_target({ kind = "Forward", scope = "mine", exclude_self = true })
            if not target then return end
            target:return_to_hand()
            ctx:source():return_to_hand()
        end,
    },
}
